import Foundation
import MLX

/// Accepts the released Cohere tensor names and the MLX Audio export names.
func normalizeCohereV2Weights(_ weights: [String: MLXArray]) -> [String: MLXArray] {
    let encoderNames = [
        ("encoder.pre_encode.conv.", "encoder.subsampler.layers."),
        ("encoder.pre_encode.out.", "encoder.subsampler.linear."),
        ("encoder.final_norm.", "encoder.out_norm."),
        (".self_attn.linear_q.", ".self_attn.q_proj."),
        (".self_attn.linear_k.", ".self_attn.k_proj."),
        (".self_attn.linear_v.", ".self_attn.v_proj."),
        (".self_attn.linear_out.", ".self_attn.o_proj."),
        (".conv.batch_norm.", ".conv.norm."),
    ]
    let decoderNames = [
        ("transf_decoder._decoder.", "decoder."),
        (".embedding.token_embedding.", ".embed_tokens."),
        (".encoder_bridge.", ".proj."),
        ("decoder.final_norm.", "decoder.norm."),
        (".self_norm.", ".input_layernorm."),
        (".self_attention.", ".self_attn."),
        (".cross_norm.", ".post_attention_layernorm."),
        (".cross_attention.", ".encoder_attn."),
        (".ffn_norm.", ".final_layernorm."),
        (".ffn.", ".mlp."),
    ]
    var result: [String: MLXArray] = [:]
    for (name, tensor) in weights {
        // Timestamp heads remain in the bundle for alignment-capable runtimes.
        if name.hasPrefix("preprocessor.") || name.hasPrefix("aux_ctc.")
            || name.hasPrefix("word_boundary_head.") || name.hasPrefix("word_timestamp_head.")
            || name.hasSuffix(".num_batches_tracked") || name == "proj_out.weight" {
            continue
        }

        var key = name
        var value = tensor
        if name.hasPrefix("encoder.") {
            key = encoderNames.reduce(key) { $0.replacingOccurrences(of: $1.0, with: $1.1) }
            if tensor.ndim == 4 && name.hasPrefix("encoder.pre_encode.conv.") {
                value = tensor.transposed(0, 2, 3, 1)
            } else if tensor.ndim == 3 && name.contains(".conv.") {
                value = tensor.transposed(0, 2, 1)
            }
        } else if name.hasPrefix("transf_decoder._decoder.") {
            key = decoderNames.reduce(key) { $0.replacingOccurrences(of: $1.0, with: $1.1) }
        } else if name.hasPrefix("model.") {
            key = String(name.dropFirst("model.".count))
        }
        if key.hasPrefix("encoder.subsampler.layers.") {
            key = key.replacingOccurrences(of: "encoder.subsampler.layers.", with: "encoder.subsampler.conv")
        }
        result[key] = value
    }
    return result
}
