# Contributing

The project welcomes reviewed model diagrams, mechanism corrections and layout improvements. A model contribution should make the public implementation easier to understand and should preserve the distinction between disclosed, inferred and unverified behavior.

## Add a compatible model variant

Install the package from the repository and find the existing full-atlas template with `llm-diagrams list`. Use a full immutable Hugging Face commit hash for the new configuration.

```bash
llm-diagrams register --id NEW_MODEL_ID --title "Model name" \
  --hf OWNER/MODEL --revision FULL_40_HEX_COMMIT \
  --template EXISTING_MODEL_ID --parameters "Parameters" --dry-run
```

Replace the placeholders and inspect the result. Repeat without `--dry-run` to register the validated variant. The raw configuration bytes are retained separately from the normalized adapter input. This command supports compatible reviewed adapters. It rejects changes to unreviewed structural fields and requires changed dimensions to affect the generated architecture. For new mechanisms, add a source-reviewed architecture or adapter.

## Add a new architecture

1. Review the public configuration, official report or model overview, and available source forward.
2. Add a model directory following [the data format](docs/data-format.md). Select the appropriate coverage and record unknown scope.
3. Reuse upstream snapshots by identity or add an immutable source snapshot with its digest, reference and original license.
4. Register the ID in `data/catalog.json`. Include the exact layer pattern, key tensor shapes, state contracts and evidence-backed module structure.
5. Add a targeted numerical or semantic regression when introducing a new mechanism.

## Validate

```bash
python -m pip install -e .
llm-diagrams build-site
python -m unittest discover -s tests -v
llm-diagrams verify
```

For mathematical changes also run the relevant reduced benchmark:

```bash
python -m pip install -e '.[numerical]'
llm-diagrams benchmark --suite all
```

Inspect the generated architecture SVG and mechanism pages for legible typography, a continuous main dataflow, accurate residual and branch connections, and appropriate detail density. Submit the reviewed inputs and code. GitHub Actions generates the published output.
