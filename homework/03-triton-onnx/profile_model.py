import torch
from thop import profile

from export import load_model, tokenize


def main():
    encoder, tokenizer = load_model()

    texts = ["I love cats"]

    input_ids, attention_mask = tokenize(tokenizer, texts)

    print("Input shape:", input_ids.shape)
    print("Attention mask shape:", attention_mask.shape)
    
    with torch.no_grad():
        macs, params = profile(
            encoder,
            inputs=(input_ids, attention_mask),
            verbose=True
        )

    print(f"MACs: {macs:,.0f}")
    print(f"Parameters: {params:,.0f}")
    print(f"GMACs: {macs / 1e9:.4f}")

    # Параметры модели
    config = encoder.model.config

    batch_size, seq_length = input_ids.shape
    hidden_size = config.hidden_size

    # Количество слоёв LayerNorm
    num_layer_norms = 1 + 2 * config.num_hidden_layers

    # Операции LayerNorm по правилам THOP
    layer_norm_flops = (
        4 * num_layer_norms
        * batch_size * seq_length * hidden_size
    )

    # Перевод MAC в FLOP
    flops = 2 * (macs - layer_norm_flops) + layer_norm_flops

    print(f"LayerNorm FLOP: {layer_norm_flops:,}")
    print(f"Total FLOP: {flops:,.0f}")
    print(f"GFLOP: {flops / 1e9:.4f}")


if __name__ == "__main__":
    main()