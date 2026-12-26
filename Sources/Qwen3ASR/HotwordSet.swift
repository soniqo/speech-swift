import AudioCommon
import Foundation
import os

/// Phrases to favor while decoding with Qwen3-ASR on MLX.
///
/// Reuse a set across calls to avoid tokenizing it repeatedly. Each transcription
/// starts a fresh match. Empty phrases and nonpositive or nonfinite scores are ignored.
public struct HotwordSet: Sendable {
    public struct Phrase: Sendable {
        public let text: String
        public let score: Float

        /// The score is added to each matching token's logit. Larger values
        /// can override the acoustic evidence, so start with a small bonus.
        public init(_ text: String, score: Float = 2) {
            self.text = text.trimmingCharacters(in: .whitespacesAndNewlines)
            self.score = score
        }
    }

    public let phrases: [Phrase]

    public init(phrases: [Phrase]) {
        self.phrases = phrases.filter { !$0.text.isEmpty && $0.score.isFinite && $0.score > 0 }
    }

    // Only compare tokenizer identity under the lock. A set shared by models
    // must not retain a tokenizer or interpret one vocabulary's IDs in another.
    private struct Compiled {
        weak var tokenizer: Qwen3Tokenizer?
        let trie: HotwordTrie
    }

    private let cache = OSAllocatedUnfairLock<Compiled?>(uncheckedState: nil)

    func makeCursor(tokenizer: Qwen3Tokenizer) -> HotwordTrie.Cursor? {
        guard !phrases.isEmpty else { return nil }
        if let trie = cache.withLockUnchecked({ $0?.tokenizer === tokenizer ? $0?.trie : nil }) {
            return trie.makeCursor()
        }

        // Byte-level BPE can encode the same phrase differently at the start
        // of a transcript and after a space.
        var patterns: [([Int], Float)] = []
        for phrase in phrases {
            for spelling in [phrase.text, " " + phrase.text] {
                let ids = tokenizer.encode(spelling)
                // Tokenizers from incomplete bundles can silently drop unknown
                // pieces. Never bias a shorter phrase in their place.
                guard !ids.isEmpty, tokenizer.decode(tokens: ids) == phrase.text else { continue }
                patterns.append((ids, phrase.score))
            }
        }
        guard !patterns.isEmpty else { return nil }
        let trie = HotwordTrie(patterns: patterns)
        cache.withLockUnchecked { $0 = Compiled(tokenizer: tokenizer, trie: trie) }
        return trie.makeCursor()
    }
}

/// Aho-Corasick transitions for logit bias. Unlike wake-word beam scoring,
/// there is no completion reward or rollback. The bonus belongs to the edge.
/// Integer links keep the graph acyclic in memory and cheap to share.
struct HotwordTrie: Sendable {
    private struct Node: Sendable {
        var next: [Int: Int] = [:]
        var failure = 0
        var bonus: Float = 0
    }

    private var nodes = [Node()]

    init(patterns: [([Int], Float)]) {
        for (tokens, score) in patterns {
            var state = 0
            for token in tokens {
                if let child = nodes[state].next[token] {
                    nodes[child].bonus = max(nodes[child].bonus, score)
                    state = child
                } else {
                    let child = nodes.count
                    nodes[state].next[token] = child
                    nodes.append(Node(bonus: score))
                    state = child
                }
            }
        }

        // Parents and their shorter suffixes must be linked before children.
        var queue = Array(nodes[0].next.values)
        var index = 0
        while index < queue.count {
            let parent = queue[index]
            index += 1
            for (token, child) in nodes[parent].next {
                nodes[child].failure = transition(from: nodes[parent].failure, token: token)
                queue.append(child)
            }
        }
    }

    private func transition(from state: Int, token: Int) -> Int {
        var source = state
        while source != 0 && nodes[source].next[token] == nil {
            source = nodes[source].failure
        }
        return nodes[source].next[token] ?? 0
    }

    func makeCursor() -> Cursor { Cursor(trie: self) }

    struct Cursor {
        fileprivate let trie: HotwordTrie
        fileprivate var state = 0

        mutating func advance(token: Int) {
            // A completed phrase can still be the prefix of a longer one.
            state = trie.transition(from: state, token: token)
        }

        func apply(to scores: inout [Float]) {
            // A continuation, a suffix match and a new phrase may all favor
            // the same token. Count the strongest bonus exactly once.
            if state == 0 {
                for (token, child) in trie.nodes[0].next where scores.indices.contains(token) {
                    scores[token] += trie.nodes[child].bonus
                }
                return
            }
            var bonuses: [Int: Float] = [:]
            var source = state
            while true {
                for (token, child) in trie.nodes[source].next {
                    bonuses[token] = max(bonuses[token] ?? 0, trie.nodes[child].bonus)
                }
                if source == 0 { break }
                source = trie.nodes[source].failure
            }
            for (token, bonus) in bonuses where scores.indices.contains(token) {
                scores[token] += bonus
            }
        }
    }
}

public extension Qwen3ASRModel {
    /// Transcribe with phrase bias alongside the usual prompt hints.
    func transcribe(
        audio: [Float], sampleRate: Int = 16000, language: String? = nil,
        maxTokens: Int = 448, context: String? = nil, hotwords: HotwordSet
    ) -> String {
        transcribe(audio: audio, sampleRate: sampleRate, options: Qwen3DecodingOptions(
            maxTokens: maxTokens, language: language, context: context, hotwords: hotwords))
    }
}
