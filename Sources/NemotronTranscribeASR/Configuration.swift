// Adapted from mlx-audio-swift at ea001a1087a813abd1d73d7267fb9f807bddb319.
// See ThirdPartyNotices/NemotronTranscribe.txt.

import Foundation
import MLXLLM
import SpeechVAD

private struct NemotronConfigKey: CodingKey {
    let stringValue: String
    var intValue: Int? { nil }
    init(_ value: String) { stringValue = value }
    init?(stringValue: String) { self.init(stringValue) }
    init?(intValue: Int) { return nil }
}

extension KeyedDecodingContainer where Key == NemotronConfigKey {
    fileprivate func value<T: Decodable>(_ key: String, _ fallback: T) throws -> T {
        try decodeIfPresent(T.self, forKey: .init(key)) ?? fallback
    }
}

struct NemotronSpeechEncoderConfiguration: Decodable, Sendable {
    var features = 128
    var width = 1280
    var layers = 32
    var heads = 10
    var factor = 8
    var expansion: Float = 4
    var qkvBias = false
    var qkNorm = true
    var preBlockNorm = true
    var scaleInput = false
    var rotaryBase: Float = 10000
    var rotaryFraction: Float = 0.5
    init() {}
    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: NemotronConfigKey.self)
        features = try c.value("feat_in", features)
        width = try c.value("d_model", width)
        layers = try c.value("n_layers", layers)
        heads = try c.value("n_heads", heads)
        factor = try c.value("subsampling_factor", factor)
        expansion = try c.value("ff_expansion", expansion)
        qkvBias = try c.value("qkv_bias", qkvBias)
        qkNorm = try c.value("qk_norm", false)
        preBlockNorm = try c.value("pre_block_norm", preBlockNorm)
        scaleInput = try c.value("xscaling", scaleInput)
        rotaryBase = try c.value("rope_base", rotaryBase)
        rotaryFraction = try c.value("rotary_fraction", 1)
        guard try c.value("subsampling", "feature_stacking") == "feature_stacking",
            try c.value("self_attention_model", "rope") == "rope",
            try c.value("attn_mode", "full") == "full", try c.value("feat_out", -1) == -1
        else {
            throw NemotronTranscribeError.invalidCheckpoint("Unsupported Nemotron speech encoder")
        }
    }
    func validate() throws {
        guard features > 0, width > 0, width % 2 == 0, layers > 0, heads > 0, width % heads == 0,
            factor > 0, expansion > 0, rotaryBase > 0,
            rotaryFraction > 0, rotaryFraction <= 1,
            Int(Float(width / heads) * rotaryFraction) >= 2,
            Int(Float(width / heads) * rotaryFraction) % 2 == 0
        else {
            throw NemotronTranscribeError.invalidCheckpoint("Invalid Nemotron speech encoder dimensions")
        }
    }
}

struct NemotronMelConfiguration: Decodable, Sendable {
    var sampleRate = 16000
    var features = 128
    var fftSize = 512
    var hopLength = 160
    var windowLength = 400
    var preemphasis: Float = 0.97
    init() {}
    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: NemotronConfigKey.self)
        sampleRate = try c.value("sample_rate", sampleRate)
        features = try c.value("features", features)
        fftSize = try c.value("n_fft", fftSize)
        hopLength = Int(Float(sampleRate) * (try c.value("window_stride", Float(0.01))))
        windowLength = Int(Float(sampleRate) * (try c.value("window_size", Float(0.025))))
        preemphasis = try c.value("preemph", preemphasis)
        let normalization = try c.decodeIfPresent(String.self, forKey: .init("normalize"))
        guard normalization == nil || normalization == "NA",
            try c.value("window", "hann") == "hann", try c.value("log", true),
            try c.value("frame_splicing", 1) == 1, try !c.value("exact_pad", false),
            try c.value("mag_power", Float(2)) == 2,
            try c.value("log_zero_guard_type", "add") == "add",
            try c.value("log_zero_guard_value", Float(pow(2.0, -24))) == Float(pow(2.0, -24))
        else {
            throw NemotronTranscribeError.invalidCheckpoint("Unsupported Nemotron log-mel preprocessing")
        }
    }
    func validate() throws {
        guard sampleRate > 0, features > 0, fftSize > 0, hopLength > 0,
            windowLength > 1, windowLength <= fftSize, preemphasis.isFinite
        else {
            throw NemotronTranscribeError.invalidCheckpoint("Invalid Nemotron log-mel configuration")
        }
    }
}

struct NemotronSpeakerSettings: Sendable {
    var numSpeakers: Int
    var fcDModel = 512
    var tfDModel = 192
    var subsamplingFactor = 8
    var fifoLen = 40
    var spkcacheLen = 188
    var spkcacheUpdatePeriod = 300
    var spkcacheSilFramesPerSpk = 1
    var predScoreThreshold: Float = 0.25
    var maxIndex = 99_999
    var scoresBoostLatest: Float = 0.05
    var strongBoostRate: Float = 0.75
    var weakBoostRate: Float = 1.5
    var minPosScoresRate: Float = 0.5

    var compression: SortformerConfig {
        SortformerConfig(
            subsamplingFactor: subsamplingFactor, spkcacheLen: spkcacheLen,
            fifoLen: fifoLen, fcDModel: fcDModel, maxSpeakers: numSpeakers,
            spkcacheUpdatePeriod: spkcacheUpdatePeriod,
            spkcacheSilFramesPerSpk: spkcacheSilFramesPerSpk,
            predScoreThreshold: predScoreThreshold, scoresBoostLatest: scoresBoostLatest,
            strongBoostRate: strongBoostRate, weakBoostRate: weakBoostRate,
            minPosScoresRate: minPosScoresRate, maxIndex: maxIndex)
    }
}

struct NemotronSpeakerConfiguration: Decodable, Sendable {
    var encoder: NemotronSpeechEncoderConfiguration
    var preprocessor = NemotronMelConfiguration()
    var modules: NemotronSpeakerSettings
    init() {
        var encoder = NemotronSpeechEncoderConfiguration()
        encoder.width = 512
        encoder.layers = 31
        encoder.heads = 8
        encoder.qkNorm = false
        encoder.rotaryFraction = 1
        self.encoder = encoder
        var modules = NemotronSpeakerSettings(numSpeakers: 8)
        modules.fifoLen = 40
        modules.spkcacheLen = 188
        modules.spkcacheUpdatePeriod = 300
        modules.spkcacheSilFramesPerSpk = 1
        modules.predScoreThreshold = 0.25
        modules.maxIndex = 99999
        modules.scoresBoostLatest = 0.05
        modules.strongBoostRate = 0.75
        modules.weakBoostRate = 1.5
        modules.minPosScoresRate = 0.5
        self.modules = modules
    }
    init(from decoder: Decoder) throws {
        self.init()
        let c = try decoder.container(keyedBy: NemotronConfigKey.self)
        guard try c.value("high_resolution", false), !c.contains(.init("transformer_encoder"))
        else {
            throw NemotronTranscribeError.invalidCheckpoint(
                "Expected Nemotron's high-resolution single speaker encoder")
        }
        encoder = try c.decode(NemotronSpeechEncoderConfiguration.self, forKey: .init("encoder"))
        preprocessor = try c.decode(NemotronMelConfiguration.self, forKey: .init("preprocessor"))
        let m = try c.nestedContainer(
            keyedBy: NemotronConfigKey.self, forKey: .init("sortformer_modules"))
        modules.numSpeakers = try m.value("num_spks", modules.numSpeakers)
        modules.fcDModel = try m.value("fc_d_model", modules.fcDModel)
        modules.tfDModel = try m.value("tf_d_model", modules.tfDModel)
        modules.subsamplingFactor = encoder.factor
        modules.spkcacheSilFramesPerSpk = try m.value(
            "spkcache_sil_frames_per_spk", modules.spkcacheSilFramesPerSpk)
        modules.predScoreThreshold = try m.value("pred_score_threshold", modules.predScoreThreshold)
        modules.maxIndex = try m.value("max_index", modules.maxIndex)
        modules.scoresBoostLatest = try m.value("scores_boost_latest", modules.scoresBoostLatest)
        modules.strongBoostRate = try m.value("strong_boost_rate", modules.strongBoostRate)
        modules.weakBoostRate = try m.value("weak_boost_rate", modules.weakBoostRate)
        modules.minPosScoresRate = try m.value("min_pos_scores_rate", modules.minPosScoresRate)
        guard try m.value("use_learnable_sil_emb", true) else {
            throw NemotronTranscribeError.invalidCheckpoint("Expected a learned speaker-cache silence embedding")
        }
    }
}

struct NemotronTranscribeConfiguration: Decodable, Sendable {
    let text: NemotronHConfiguration
    var speech = NemotronSpeechEncoderConfiguration()
    var speaker = NemotronSpeakerConfiguration()
    var preprocessor = NemotronMelConfiguration()
    var outputDimension = 2688
    var audioToken = "<|audio|>"
    var eosTokenIDs = [11]
    var padTokenID = 0
    var windowLength = 500
    var leftContext = 50
    var rightContext = 50
    var speakerMode = "thresholded"
    var speakerThreshold: Float? = 0.5
    var speakerScale: Float = 1

    static func checkpoint(from data: Data) throws -> Self {
        guard var root = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              root["model_type"] as? String == "nemo_speechlm",
              let quantization = root["quantization_config"] as? [String: Any],
              quantization["quant_algo"] as? String == "MIXED_PRECISION",
              var backbone = root["llm_config"] as? [String: Any],
              let layers = backbone["layers_block_type"] as? [String], !layers.isEmpty,
              backbone["moe_latent_size"] == nil || backbone["moe_latent_size"] is NSNull else {
            throw NemotronTranscribeError.invalidCheckpoint("Expected a Nemotron Transcribe NVFP4 checkpoint")
        }
        let blockType = ["mamba": "M", "attention": "*", "moe": "E", "mlp": "-"]
        let pattern = layers.compactMap { blockType[$0] }
        guard pattern.count == layers.count else {
            throw NemotronTranscribeError.invalidCheckpoint("Invalid Nemotron decoder layer type")
        }
        backbone["hybrid_override_pattern"] = pattern.joined()
        backbone["num_hidden_layers"] = layers.count
        if let limits = backbone["time_step_limit"] as? [Any] {
            guard limits.count == 2, let minimum = limits[0] as? NSNumber else {
                throw NemotronTranscribeError.invalidCheckpoint("Invalid Nemotron time step limits")
            }
            backbone["time_step_limit_min"] = minimum
            if let maximum = limits[1] as? NSNumber {
                backbone["time_step_limit_max"] = maximum
            } else if (limits[1] as? [String: String])?["__float__"] != "Infinity" {
                throw NemotronTranscribeError.invalidCheckpoint("Invalid Nemotron time step limit")
            }
        }
        root["llm_config"] = backbone
        return try JSONDecoder().decode(Self.self, from: JSONSerialization.data(withJSONObject: root))
    }
    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: NemotronConfigKey.self)
        text = try c.decode(NemotronHConfiguration.self, forKey: .init("llm_config"))
        let lm = try c.nestedContainer(keyedBy: NemotronConfigKey.self, forKey: .init("llm_config"))
        guard try lm.value("model_type", "") == "nemotron_h",
            try c.value("prompt_format", "nemotron3p5") == "nemotron3p5"
        else {
            throw NemotronTranscribeError.invalidCheckpoint("Expected the Nemotron-H speech language backbone")
        }
        audioToken = try c.value("audio_locator_tag", audioToken)
        padTokenID = try c.value("pad_token_id", padTokenID)
        if let ids = try? c.decode([Int].self, forKey: .init("eos_token_id")) {
            eosTokenIDs = ids
        } else {
            eosTokenIDs = [try c.value("eos_token_id", 11)]
        }
        let perception = try c.nestedContainer(
            keyedBy: NemotronConfigKey.self, forKey: .init("perception"))
        preprocessor = try perception.decode(
            NemotronMelConfiguration.self, forKey: .init("preprocessor"))
        outputDimension = try perception.decode(Int.self, forKey: .init("output_dim"))
        let adapter = try perception.nestedContainer(
            keyedBy: NemotronConfigKey.self, forKey: .init("modality_adapter"))
        let target = try adapter.value("_target_", "")
        guard target.split(separator: ".").last == "IdentityConnector",
            !perception.contains(.init("rote"))
                || (try? perception.decodeNil(forKey: .init("rote"))) == true
        else {
            throw NemotronTranscribeError.invalidCheckpoint("Unsupported Nemotron perception adapter")
        }
        let pe = try c.nestedContainer(
            keyedBy: NemotronConfigKey.self, forKey: .init("pe_encoder_config"))
        speech = try pe.decode(
            NemotronSpeechEncoderConfiguration.self, forKey: .init("asr_encoder_cfg"))
        speaker = try pe.decode(
            NemotronSpeakerConfiguration.self, forKey: .init("diarization_model_cfg"))
        windowLength = try pe.value("online_inference_length", windowLength)
        leftContext = max(0, try pe.value("chunk_left_context", leftContext))
        rightContext = max(0, try pe.value("chunk_right_context", rightContext))
        speakerMode = try pe.value("speaker_feature_mode", speakerMode)
        speakerThreshold = try pe.decodeIfPresent(
            Float.self, forKey: .init("speaker_activity_threshold"))
        speakerScale = try pe.value("spk_kernel_scale", speakerScale)
        speaker.modules.fifoLen = try pe.value("diar_fifo_len", speaker.modules.fifoLen)
        speaker.modules.spkcacheLen = try pe.value("diar_spkcache_len", speaker.modules.spkcacheLen)
        speaker.modules.spkcacheUpdatePeriod = try pe.value(
            "diar_spkcache_update_period", speaker.modules.spkcacheUpdatePeriod)
        let diarNormalization = try pe.decodeIfPresent(
            String.self, forKey: .init("diar_normalize_type"))
        guard try pe.value("asr_encoder_type", "transformer") == "transformer",
            try pe.value("speaker_feature_config_version", 0) == 1,
            try pe.value("asr_normalize_type", "per_feature") == "per_feature",
            diarNormalization == nil || diarNormalization == "NA"
        else {
            throw NemotronTranscribeError.invalidCheckpoint("Unsupported Nemotron parallel expert configuration")
        }
        try validate()
    }
    func validate() throws {
        try speech.validate()
        try speaker.encoder.validate()
        try preprocessor.validate()
        try speaker.preprocessor.validate()
        let m = speaker.modules
        guard outputDimension == text.hiddenSize, speech.features == preprocessor.features,
            speaker.encoder.features == preprocessor.features,
            speaker.preprocessor.sampleRate == preprocessor.sampleRate,
            speech.factor == speaker.encoder.factor,
            m.subsamplingFactor == speech.factor, m.fcDModel == speaker.encoder.width,
            m.numSpeakers > 0, m.tfDModel > 0, windowLength > 0,
            m.fifoLen >= 0, m.spkcacheUpdatePeriod > 0, m.spkcacheSilFramesPerSpk >= 0,
            m.spkcacheLen >= (1 + m.spkcacheSilFramesPerSpk) * m.numSpeakers,
            text.hiddenSize > 0, text.vocabSize > 0, text.numHiddenLayers > 0,
            text.numAttentionHeads > 0, text.numKeyValueHeads > 0,
            text.mambaNumHeads > 0, text.mambaHeadDim > 0, text.nGroups > 0,
            text.ssmStateSize > 0, text.convKernel > 0, text.nRoutedExperts > 0,
            text.numExpertsPerTok > 0, text.numExpertsPerTok <= text.nRoutedExperts,
            speakerScale.isFinite, padTokenID >= 0, padTokenID < text.vocabSize,
            !eosTokenIDs.isEmpty, eosTokenIDs.allSatisfy({ $0 >= 0 && $0 < text.vocabSize }),
            !audioToken.isEmpty,
            (speakerMode == "thresholded" && speakerThreshold.map { (0 ... 1).contains($0) } == true)
                || (speakerMode == "continuous" && speakerThreshold == nil)
        else {
            throw NemotronTranscribeError.invalidCheckpoint(
                "Invalid Nemotron parallel expert dimensions or speaker features")
        }
    }
}
