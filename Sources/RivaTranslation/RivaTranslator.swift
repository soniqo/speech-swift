import AudioCommon
import Foundation
import MLX
import MLXCommon
import MLXLLM
import MLXLMCommon
import SpeechRuntime

/// On-device text translation between English and the locales in NVIDIA's Riva v2 template.
public final class RivaTranslator: Sendable {
    public static let defaultModelId = "aufklarer/Riva-Translate-4B-Instruct-v2-MLX-4bit"

    public let contextLength: Int

    private static let cacheCeiling = 256 * 1024 * 1024
    private let model: ModelContainer
    private let inference = InferenceGate()

    private init(model: ModelContainer, contextLength: Int) {
        self.model = model
        self.contextLength = contextLength
    }

    /// Downloads and caches a Riva v2 MLX bundle, then loads it for inference.
    public static func fromPretrained(
        modelId: String = defaultModelId,
        cacheDir: URL? = nil,
        progressHandler: ((Double) -> Void)? = nil
    ) async throws -> RivaTranslator {
        let directory = try cacheDir ?? HuggingFaceDownloader.getCacheDirectory(for: modelId)
        try await HuggingFaceDownloader.downloadWeights(
            modelId: modelId,
            to: directory,
            additionalFiles: ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja"],
            progressHandler: progressHandler)
        return try await load(from: directory)
    }

    /// Loads a local Riva v2 MLX bundle containing the standalone chat template.
    public static func load(from directory: URL) async throws -> RivaTranslator {
        let configuration = try JSONDecoder().decode(
            RivaModelConfiguration.self,
            from: Data(contentsOf: directory.appendingPathComponent("config.json")))
        let contextLength = try configuration.validatedContextLength()
        let template = try String(
            contentsOf: directory.appendingPathComponent("chat_template.jinja"), encoding: .utf8)
        guard !template.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw RivaTranslationError.emptyChatTemplate
        }

        try Task.checkCancellation()
        let cacheLease = MLXCacheLimitCoordinator.shared.acquire(ceiling: cacheCeiling)
        defer { cacheLease?.release() }
        let model = try await LLMModelFactory.shared.loadContainer(
            from: directory, using: RivaTokenizerLoader(chatTemplate: template))
        return RivaTranslator(model: model, contextLength: contextLength)
    }

    /// Translates text with greedy decoding. Locale codes follow the upstream template.
    /// The prompt and output share the model's context window.
    public func translate(
        _ text: String, from source: String, to target: String, maxTokens: Int = 512
    ) async throws -> String {
        let request = try RivaTranslationRequest(text, source: source, target: target, maxTokens: maxTokens)
        try Task.checkCancellation()
        guard !request.text.isEmpty else { return "" }

        let permit = try await inference.acquire()
        defer { permit.release() }
        let cacheLease = MLXCacheLimitCoordinator.shared.acquire(ceiling: Self.cacheCeiling)
        defer { cacheLease?.release() }

        return try await model.perform { context in
            try Task.checkCancellation()
            let prompt = try context.tokenizer.applyChatTemplate(messages: request.messages)
            let maxTokens = try request.generationLimit(
                promptTokens: prompt.count, contextLength: self.contextLength)
            let (events, task) = try generateTokensTask(
                input: LMInput(tokens: MLXArray(prompt)),
                parameters: GenerateParameters(maxTokens: maxTokens, temperature: 0),
                context: context)
            var tokens = [Int]()
            for await event in events {
                if let token = event.token { tokens.append(token) }
            }
            // Hold the inference permit until the generation task has synchronized its stream.
            await task.value
            try Task.checkCancellation()
            return context.tokenizer.decode(tokenIds: tokens, skipSpecialTokens: true)
                .trimmingCharacters(in: .whitespacesAndNewlines)
        }
    }
}

struct RivaModelConfiguration: Decodable {
    let modelType: String
    let contextLength: Int

    private enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case contextLength = "max_position_embeddings"
    }

    func validatedContextLength() throws -> Int {
        guard modelType == "mistral", contextLength > 0 else {
            throw RivaTranslationError.invalidModelConfiguration
        }
        return contextLength
    }
}
