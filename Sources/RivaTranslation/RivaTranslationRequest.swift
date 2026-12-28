import Foundation

public enum RivaTranslationError: Error, Equatable {
    case unsupportedLanguagePair(source: String, target: String)
    case invalidMaxTokens
    case invalidModelConfiguration
    case emptyChatTemplate
    case contextLimitExceeded(promptTokens: Int, contextLength: Int)
}

struct RivaTranslationRequest: Sendable {
    // The pair keys in NVIDIA's standalone v2 chat template.
    private static let englishPartners: Set<String> = [
        "ar", "bg", "cs", "da", "de", "el", "es", "es-es", "es-us", "et", "fi",
        "fr", "hi", "hr", "hu", "id", "it", "ja", "ko", "lt", "lv", "nl", "no",
        "pl", "pt", "pt-br", "pt-pt", "ro", "ru", "sk", "sl", "sv", "th", "tr",
        "uk", "vi", "zh", "zh-cn", "zh-tw",
    ]

    let text: String
    let pair: String
    let maxTokens: Int

    init(_ text: String, source: String, target: String, maxTokens: Int) throws {
        let source = Self.normalize(source)
        let target = Self.normalize(target)
        let fromEnglish = source == "en" && Self.englishPartners.contains(target)
        // The released template provides pt-PT as a target only.
        let toEnglish = target == "en" && source != "pt-pt" && Self.englishPartners.contains(source)
        guard fromEnglish || toEnglish else {
            throw RivaTranslationError.unsupportedLanguagePair(source: source, target: target)
        }
        guard maxTokens > 0 else { throw RivaTranslationError.invalidMaxTokens }

        self.text = text.trimmingCharacters(in: .whitespacesAndNewlines)
        self.pair = "\(source)-\(target)"
        self.maxTokens = maxTokens
    }

    var messages: [[String: String]] {
        [
            ["role": "system", "content": pair],
            ["role": "user", "content": text],
        ]
    }

    func generationLimit(promptTokens: Int, contextLength: Int) throws -> Int {
        guard promptTokens < contextLength else {
            throw RivaTranslationError.contextLimitExceeded(
                promptTokens: promptTokens, contextLength: contextLength)
        }
        return min(maxTokens, contextLength - promptTokens)
    }

    private static func normalize(_ language: String) -> String {
        language.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
            .replacingOccurrences(of: "_", with: "-")
    }
}
