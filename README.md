# Model Explorer

Model Explorer is a local VS Code extension for browsing SafeTensors metadata.

## Run locally

1. Open this folder in VS Code and press F5 to start **Run Model Explorer**.
2. In the Extension Development Host, run **Model Explorer: Open Checkpoint** from the Command Palette. The picker is titled **Model Explorer: Open Checkpoint**. Choose a local `.safetensors` file or a `.safetensors.index.json` index.
3. Select a block or component in the Architecture pane, or choose **All tensors**. Search by tensor name, data type, or group and select a tensor to see its details.

No build step or runtime dependencies are required. The extension reads SafeTensors headers and available model settings from a nearby `config.json`.

The tensor list works without a model configuration. Group names use recognized tensor naming conventions. **Stored tensor elements** includes every element represented in the checkpoint, including buffers and any separately stored copies of weights.

To browse a sharded checkpoint, keep its index and referenced shard files together. The index editor reads one header at a time. If a shard file is missing, the inspector names the missing file.
