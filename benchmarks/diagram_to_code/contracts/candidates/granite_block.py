def forward(x, norm1, norm2, attention, mlp, scale):
    attention_output = attention(norm1(x))
    x = x + attention_output * scale
    mlp_output = mlp(norm2(x))
    return x + mlp_output * scale
