"""
Lecture 10: Training utilities following Section 5 of the paper "Attention Is All You Need"
and a small demo (Copy Task) to verify the Transformer works end to end!

Paper reference:
- Section 5.3 (Optimizer): Adam (beta1=0.9, beta2=0.98, eps=1e-9) + equation (3) Warmup Learning Rate
- Section 5.4 (Regularization): Label Smoothing epsilon_ls = 0.1
"""

import torch
import torch.nn as nn
from transformer import Transformer


def compute_noam_lr(step_num, d_model, warmup_steps=4000):
    """
    Equation (3) in Section 5.3 of the paper:
    lrate = d_model^(-0.5) * min(step_num^(-0.5), step_num * warmup_steps^(-1.5))
    """
    step = max(step_num, 1)  # avoid division by zero at step 0
    term1 = step ** (-0.5)
    term2 = step * (warmup_steps ** (-1.5))
    return (d_model ** (-0.5)) * min(term1, term2)


def greedy_decode(model, src_tokens, max_len, sos_id, eos_id):
    """
    Simplest auto-regressive inference (Greedy Search):
    at each step pick the highest-probability token, append it, and repeat until <eos>.
    """
    model.eval()
    device = src_tokens.device

    with torch.no_grad():
        # Start the target sentence with just one <sos> token: shape (1, 1)
        generated = torch.tensor([[sos_id]], dtype=torch.long, device=device)

        for _ in range(max_len):
            logits = model(src_tokens, generated)       # (1, cur_len, vocab_size)
            last_token_logits = logits[:, -1, :]        # only take the prediction at the last position
            next_token_id = torch.argmax(last_token_logits, dim=-1, keepdim=True)

            # Append the newly predicted token to the target sentence
            generated = torch.cat([generated, next_token_id], dim=1)

            if next_token_id.item() == eos_id:
                break

    return generated


def run_tiny_demo():
    """
    Tiny test (Copy Task): teach the Transformer to copy the input sequence!
    Vocabulary: 0=<pad>, 1=<sos>, 2=<eos>, 3..9=the numbers to copy.
    """
    torch.manual_seed(42)

    pad_id, sos_id, eos_id = 0, 1, 2
    vocab_size = 10
    d_model = 32

    model = Transformer(
        src_vocab_size=vocab_size,
        tgt_vocab_size=vocab_size,
        d_model=d_model,
        num_layers=2,
        num_heads=4,
        d_ff=64,
        dropout=0.1,
        pad_id=pad_id,
        share_weights=True,
    )

    # Section 5.3: Adam with beta1=0.9, beta2=0.98, eps=1e-9
    optimizer = torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)

    # Section 5.4: CrossEntropyLoss with built-in label_smoothing=0.1, ignoring <pad>
    criterion = nn.CrossEntropyLoss(ignore_index=pad_id, label_smoothing=0.1)

    # Create a dummy batch: teach the model to copy the source sentence
    src_tokens = torch.tensor([
        [3, 5, 7, 9, eos_id],
        [4, 6, 8, eos_id, pad_id],
    ])
    # Outputs (shifted right): prepend <sos> as the Decoder input
    tgt_input = torch.tensor([
        [sos_id, 3, 5, 7, 9],
        [sos_id, 4, 6, 8, pad_id],
    ])
    # Expected answer at each Decoder position
    tgt_expected = torch.tensor([
        [3, 5, 7, 9, eos_id],
        [4, 6, 8, eos_id, pad_id],
    ])

    model.train()
    for step in range(1, 201):
        # Update the learning rate with the Warmup formula (Section 5.3)
        lr = compute_noam_lr(step, d_model=d_model, warmup_steps=40)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        optimizer.zero_grad()

        logits = model(src_tokens, tgt_input)   # (batch, tgt_len, vocab_size)

        # Flatten the first 2 dimensions to feed into CrossEntropyLoss
        loss = criterion(logits.reshape(-1, vocab_size), tgt_expected.reshape(-1))
        loss.backward()
        optimizer.step()

        if step % 50 == 0:
            print(f"Step {step:3d} | lr={lr:.5f} | loss={loss.item():.4f}")

    # Test Inference (Greedy Decode) on the first sentence [3, 5, 7, 9, <eos>]
    test_src = torch.tensor([[3, 5, 7, 9, eos_id]])
    pred = greedy_decode(model, test_src, max_len=6, sos_id=sos_id, eos_id=eos_id)
    print("\nSource input: ", test_src.tolist()[0])
    print("Model prediction:", pred.tolist()[0])


if __name__ == "__main__":
    run_tiny_demo()
