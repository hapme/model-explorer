const fs = require('node:fs/promises');
const path = require('node:path');
const { TextDecoder } = require('node:util');

const MAX_HEADER_BYTES = 100_000_000;
const MAX_CONFIG_BYTES = 1_000_000;
const shardFilename = /^[^/\\:\x00]+\.safetensors$/i;
const decoder = new TextDecoder('utf-8', { fatal: true });

async function readExactly(file, buffer, position) {
  let offset = 0;
  while (offset < buffer.length) {
    const { bytesRead } = await file.read(buffer, offset, buffer.length - offset, position + offset);
    if (!bytesRead) throw new Error('The file ended while reading metadata.');
    offset += bytesRead;
  }
}

function parseObject(buffer, label) {
  let value;
  try {
    value = JSON.parse(decoder.decode(buffer));
  } catch {
    throw new Error(label + ' is not valid UTF-8 JSON.');
  }
  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    throw new Error(label + ' must be a JSON object.');
  }
  return value;
}

function tensorGroup(name) {
  const block = /^(?:model\.layers|transformer\.h|gpt_neox\.layers)\.(\d+)\./.exec(name);
  if (block) return 'Block ' + block[1];
  if (/^(?:model\.embed_tokens|transformer\.wte|gpt_neox\.embed_in)\./.test(name)) return 'Token embedding';
  if (/^(?:model\.norm|transformer\.ln_f|gpt_neox\.final_layer_norm)\./.test(name)) return 'Final norm';
  if (/^(?:lm_head|embed_out)\./.test(name)) return 'Output projection';
  return 'Other';
}

async function readSafeTensors(filename) {
  const file = await fs.open(filename, 'r');
  try {
    const { size } = await file.stat({ bigint: true });
    if (size < 8n) throw new Error('The SafeTensors length prefix is incomplete.');
    const prefix = Buffer.alloc(8);
    await readExactly(file, prefix, 0);
    const headerLength = prefix.readBigUInt64LE();
    if (headerLength < 2n || headerLength > BigInt(MAX_HEADER_BYTES) || headerLength > size - 8n) {
      throw new Error('The SafeTensors header length is invalid.');
    }
    const bytes = Buffer.alloc(Number(headerLength));
    await readExactly(file, bytes, 8);
    if (bytes[0] !== 0x7b) throw new Error('The SafeTensors header must begin with a JSON object.');
    const header = parseObject(bytes, 'The SafeTensors header');
    const payloadLength = size - 8n - headerLength;
    const tensors = [];
    const ranges = [];
    for (const [name, entry] of Object.entries(header)) {
      if (name === '__metadata__') continue;
      const { dtype, shape, data_offsets: offsets } = entry ?? {};
      if (typeof dtype !== 'string' || !dtype || !Array.isArray(shape) ||
          !shape.every(dimension => Number.isSafeInteger(dimension) && dimension >= 0) ||
          !Array.isArray(offsets) || offsets.length !== 2 ||
          !offsets.every(offset => Number.isSafeInteger(offset) && offset >= 0) ||
          offsets[0] > offsets[1] || BigInt(offsets[1]) > payloadLength) {
        throw new Error('Invalid SafeTensors metadata for tensor "' + name + '".');
      }
      ranges.push(offsets);
      tensors.push({
        name, dtype, shape, group: tensorGroup(name),
        elements: shape.reduce((total, dimension) => total * BigInt(dimension), 1n).toString(),
        bytes: String(offsets[1] - offsets[0])
      });
    }
    ranges.sort(([startA, endA], [startB, endB]) => startA - startB || endA - endB);
    let nextOffset = 0n;
    for (const [start, end] of ranges) {
      if (BigInt(start) !== nextOffset) throw new Error('The SafeTensors data offsets overlap or leave a gap.');
      nextOffset = BigInt(end);
    }
    if (nextOffset !== payloadLength) throw new Error('The SafeTensors data offsets do not match the file size.');
    return tensors;
  } finally {
    await file.close();
  }
}

async function readJsonFile(filename, sizeLimit, label) {
  const file = await fs.open(filename, 'r');
  try {
    const { size } = await file.stat();
    if (size > sizeLimit) throw new Error(label + ' is too large.');
    const buffer = Buffer.alloc(size);
    await readExactly(file, buffer, 0);
    return parseObject(buffer, label);
  } finally {
    await file.close();
  }
}

async function loadConfig(directory) {
  try {
    const config = await readJsonFile(path.join(directory, 'config.json'), MAX_CONFIG_BYTES, 'config.json');
    const fields = {
      'Model type': config.model_type,
      'Hidden size': config.hidden_size,
      'Transformer blocks': config.num_hidden_layers ?? config.num_layers,
      'Attention heads': config.num_attention_heads ?? config.num_heads,
      'Key/value heads': config.num_key_value_heads,
      'Vocabulary size': config.vocab_size,
      'Tied embeddings': config.tie_word_embeddings
    };
    return { fields: Object.fromEntries(Object.entries(fields).filter(([, value]) =>
      ['string', 'number', 'boolean'].includes(typeof value)
    )) };
  } catch (error) {
    return { fields: {}, warning: error.code === 'ENOENT' ? undefined : 'Could not read config.json. Tensor metadata is still available.' };
  }
}

async function readIndex(filename) {
  const { weight_map: weights } = await readJsonFile(filename, MAX_HEADER_BYTES, 'The SafeTensors index');
  if (!weights || typeof weights !== 'object' || Array.isArray(weights) || !Object.keys(weights).length) {
    throw new Error('The SafeTensors index needs a nonempty weight_map.');
  }
  const shards = new Map();
  for (const [tensor, shard] of Object.entries(weights)) {
    if (typeof shard !== 'string' || !shardFilename.test(shard)) {
      throw new Error('Shard references must be SafeTensors filenames in the index directory.');
    }
    if (!shards.has(shard)) shards.set(shard, []);
    shards.get(shard).push(tensor);
  }

  const tensors = [];
  for (const [shard, names] of shards) {
    let entries;
    try {
      entries = await readSafeTensors(path.join(path.dirname(filename), shard));
    } catch (error) {
      const reason = error.code === 'ENOENT' ? 'File is missing.' : error.message;
      throw new Error('Could not read shard "' + shard + '". ' + reason);
    }
    const byName = new Map(entries.map(tensor => [tensor.name, tensor]));
    for (const name of names) {
      const tensor = byName.get(name);
      if (!tensor) throw new Error('The index lists "' + name + '" but the tensor is missing from "' + shard + '".');
      tensors.push({ ...tensor, shard });
    }
  }
  return { tensors, scope: 'Sharded checkpoint • ' + shards.size + (shards.size === 1 ? ' file' : ' files') };
}

async function readCheckpoint(filename) {
  const name = path.basename(filename);
  const isIndex = name.toLowerCase().endsWith('.safetensors.index.json');
  const [metadata, config] = await Promise.all([
    isIndex ? readIndex(filename) : readSafeTensors(filename).then(tensors => ({ tensors })),
    loadConfig(path.dirname(filename))
  ]);
  const { tensors } = metadata;
  const scope = metadata.scope ?? (/-\d+-of-\d+\.safetensors$/i.test(name)
    ? 'Single shard • Open the checkpoint index to view all shards.'
    : undefined);
  const sorted = new Intl.Collator('en', { numeric: true });
  tensors.sort((a, b) => sorted.compare(a.name, b.name));
  return {
    name,
    scope,
    tensors,
    config: config.fields,
    warning: config.warning,
    elements: tensors.reduce((total, tensor) => total + BigInt(tensor.elements), 0n).toString(),
    bytes: tensors.reduce((total, tensor) => total + BigInt(tensor.bytes), 0n).toString()
  };
}

module.exports = { readCheckpoint };
