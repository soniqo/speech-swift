import AudioCommon
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Tokenizers
import VoiceChat

public enum NemotronTranscribeError: Error, Equatable {
    case invalidCheckpoint(String)
    case invalidAudio
    case invalidPrompt
    case contextLimit
}

/// Offline NVIDIA Nemotron 3.5 Transcribe using the mixed NVFP4 checkpoint.
public final class NemotronTranscribeModel: Module, SpeechRecognitionModel {
    public static let defaultModelId = "aufklarer/Nemotron-3.5-Transcribe-30B-A4B-MLX-NVFP4"

    static let weightFiles = [
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
        "perception.safetensors",
    ]
    static let requiredFiles = weightFiles + ["config.json", "tokenizer.json", "tokenizer_config.json"]

    let llm: VoiceChatNemotronHModel
    let perception: NemotronPerception
    private let configuration: NemotronTranscribeConfiguration
    private let tokenizer: any Tokenizers.Tokenizer
    private let audioTokenID: Int
    private let inferenceLock = NSLock()

    public var inputSampleRate: Int { configuration.preprocessor.sampleRate }

    private init(
        configuration: NemotronTranscribeConfiguration, tokenizer: any Tokenizers.Tokenizer,
        audioTokenID: Int
    ) {
        self.configuration = configuration
        self.tokenizer = tokenizer
        self.audioTokenID = audioTokenID
        llm = VoiceChatNemotronHModel(configuration.text, nvfp4Experts: true)
        perception = NemotronPerception(configuration)
        super.init()
    }

    public static func fromPretrained(
        modelId: String = defaultModelId,
        cacheDir: URL? = nil,
        offlineMode: Bool = false,
        progressHandler: ((Double) -> Void)? = nil
    ) async throws -> NemotronTranscribeModel {
        let directory = try HuggingFaceDownloader.getCacheDirectory(for: modelId, basePath: cacheDir)
        try await HuggingFaceDownloader.downloadFiles(
            modelId: modelId, to: directory, files: requiredFiles,
            offlineMode: offlineMode, progressHandler: progressHandler)
        return try await load(from: directory)
    }

    public static func load(from directory: URL) async throws -> NemotronTranscribeModel {
        let data = try Data(contentsOf: directory.appendingPathComponent("config.json"))
        let configuration = try NemotronTranscribeConfiguration.checkpoint(from: data)
        let tokenizer = try await AutoTokenizer.from(modelFolder: directory, strict: false)
        let audioIDs = tokenizer.encode(text: configuration.audioToken, addSpecialTokens: false)
        guard audioIDs.count == 1, let audioID = audioIDs.first, audioID >= 0 else {
            throw NemotronTranscribeError.invalidCheckpoint("Invalid audio placeholder token")
        }

        let model = NemotronTranscribeModel(
            configuration: configuration, tokenizer: tokenizer, audioTokenID: audioID)
        let weights = try NemotronModelOptWeights.tensors(
            in: directory, shards: weightFiles, expertCount: configuration.text.nRoutedExperts)
        try NemotronModelOptWeights.installQuantization(in: model, weights: weights)
        try model.update(parameters: ModuleParameters.unflattened(weights), verify: .all)
        model.train(false)
        eval(model)
        return model
    }

    public func transcribe(audio: [Float], sampleRate: Int, language: String?) -> String {
        (try? transcribeText(audio: audio, sampleRate: sampleRate, language: language)) ?? ""
    }

    public func transcribeText(
        audio: [Float], sampleRate: Int, language: String? = nil,
        context: String? = nil, maxTokens: Int = 16_384
    ) throws -> String {
        guard sampleRate > 0, !audio.isEmpty, audio.allSatisfy(\.isFinite) else {
            throw NemotronTranscribeError.invalidAudio
        }
        guard maxTokens > 0 else { throw NemotronTranscribeError.contextLimit }
        let samples = AudioFileLoader.resample(audio, from: sampleRate, to: inputSampleRate)
        guard samples.count >= configuration.preprocessor.hopLength else {
            throw NemotronTranscribeError.invalidAudio
        }

        let prompt = Self.prompt(
            language: language, context: context, audioToken: configuration.audioToken)
        let ids = tokenizer.encode(text: prompt, addSpecialTokens: false)
        let slots = ids.indices.filter { ids[$0] == audioTokenID }
        guard slots.count == 1, let slot = slots.first,
              ids.allSatisfy({ $0 == audioTokenID || (0..<configuration.text.vocabSize).contains($0) }) else {
            throw NemotronTranscribeError.invalidPrompt
        }
        let frames = samples.count / configuration.preprocessor.hopLength
        let factor = configuration.speech.factor
        let audioTokens = (frames - 1) / factor + 1
        let length = ids.count - 1 + audioTokens
        let maxContext = 65_536
        guard length < maxContext else { throw NemotronTranscribeError.contextLimit }
        let outputLimit = min(maxTokens, maxContext - length)

        inferenceLock.lock()
        defer { inferenceLock.unlock() }
        let embeddings = perception(MLXArray(samples))
        let left = llm.embed(MLXArray(ids[..<slot].map(Int32.init)).expandedDimensions(axis: 0))
        let right = llm.embed(MLXArray(ids[(slot + 1)...].map(Int32.init)).expandedDimensions(axis: 0))
        let input = concatenated([left, embeddings.asType(left.dtype), right], axis: 1)
        let cache = llm.newCache(parameters: nil)

        // Prefill audio and text in bounded blocks, projecting logits for the last position.
        let chunk = 512
        let inputLength = input.dim(1)
        var offset = 0
        while inputLength - offset > chunk {
            try Task.checkCancellation()
            let end = offset + chunk
            let hidden = llm.callBackbone(embeddings: input[0..., offset..<end, 0...], cache: cache)
            eval([hidden] + cache.flatMap { $0.state })
            offset = end
        }
        let hidden = llm.callBackbone(embeddings: input[0..., offset..., 0...], cache: cache)
        var logits = llm.project(hidden[0..., (-1)..., 0...])

        let stops = Set(configuration.eosTokenIDs)
        var generated: [Int] = []
        for step in 0..<outputLimit {
            try Task.checkCancellation()
            let token = argMax(logits[0, -1, 0...], axis: 0).item(Int.self)
            if stops.contains(token) { break }
            generated.append(token)
            if step + 1 == outputLimit { break }
            logits = llm(MLXArray([Int32(token)]).reshaped(1, 1), cache: cache)
            eval([logits] + cache.flatMap { $0.state })
        }
        return tokenizer.decode(tokens: generated, skipSpecialTokens: true)
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    static func prompt(language: String?, context: String?, audioToken: String) -> String {
        var instruction = """
            Produce a verbatim transcript of the audio. Preserve named entities, abbreviations, numbers, dates, measurements, acronyms, and technical terms as clearly as possible. Keep the same language as spoken and do not translate.
            """
        if let language, !language.isEmpty { instruction += " The spoken language is \(language)." }
        if let context, !context.isEmpty { instruction += "\nContextual vocabulary: \(context)" }
        return "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n"
            + instruction + " \(audioToken)<|im_end|>\n<|im_start|>assistant\n<think></think>"
    }
}
