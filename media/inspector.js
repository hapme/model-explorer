const vscode = acquireVsCodeApi();
const byId = id => document.getElementById(id);
const format = new Intl.NumberFormat();
const groups = new Intl.Collator('en', { numeric: true });
const pageSize = 75;
let checkpoint;
let filtered = [];
let page = 0;
let selected;
let activeGroup = '';

function field(label, value) {
  const row = document.createElement('div');
  const name = document.createElement('dt');
  const data = document.createElement('dd');
  name.textContent = label;
  data.textContent = value;
  row.append(name, data);
  return row;
}

function byteSize(bytes) {
  const value = BigInt(bytes);
  const largest = 1024n ** 4n;
  let unit = 1n;
  const suffixes = ['B', 'KiB', 'MiB', 'GiB', 'TiB'];
  let index = 0;
  while (value >= unit * 1024n && unit < largest) {
    unit *= 1024n;
    index++;
  }
  if (!index) return format.format(value) + ' B';
  const rounded = (value * 10n + unit / 2n) / unit;
  return format.format(rounded / 10n) + '.' + (rounded % 10n) + ' ' + suffixes[index];
}

function selectTensor(tensor) {
  selected = tensor;
  byId('tensor-name').textContent = tensor?.name ?? 'No tensors to display.';
  const rows = tensor ? [
    field('Shape', '[' + tensor.shape.map(dimension => format.format(dimension)).join(', ') + ']'),
    field('Data type', tensor.dtype),
    field('Elements', format.format(BigInt(tensor.elements))),
    field('Stored size', format.format(BigInt(tensor.bytes)) + ' bytes'),
    field('Group', tensor.group)
  ] : [];
  if (tensor?.shard) rows.push(field('Shard', tensor.shard));
  byId('tensor-fields').replaceChildren(...rows);
}

function showPage() {
  const offset = page * pageSize;
  const visible = filtered.slice(offset, offset + pageSize);
  if (!visible.includes(selected)) selectTensor(visible[0]);

  const rows = visible.map(tensor => {
    const button = document.createElement('button');
    button.className = 'tensor';
    button.type = 'button';
    button.setAttribute('aria-pressed', String(tensor === selected));
    const name = document.createElement('span');
    name.className = 'tensor-name';
    name.textContent = tensor.name;
    const type = document.createElement('span');
    type.className = 'tensor-type';
    type.textContent = tensor.dtype;
    button.append(name, type);
    button.addEventListener('click', () => {
      byId('tensors').querySelector('[aria-pressed="true"]')?.setAttribute('aria-pressed', 'false');
      selectTensor(tensor);
      button.setAttribute('aria-pressed', 'true');
      saveState();
    });
    return button;
  });
  byId('tensors').replaceChildren(...rows);
  byId('tensors').scrollTop = 0;
  byId('results').textContent = filtered.length
    ? format.format(offset + 1) + '–' + format.format(offset + visible.length) + ' of ' + format.format(filtered.length)
    : 'No matching tensors';
  byId('previous').disabled = page === 0;
  byId('next').disabled = offset + pageSize >= filtered.length;
}

function saveState() {
  vscode.setState({ query: byId('search').value, group: activeGroup, page, tensor: selected?.name });
}

function filterTensors(startPage = 0) {
  const query = byId('search').value.trim().toLowerCase();
  filtered = checkpoint.tensors.filter(tensor =>
    (!activeGroup || tensor.group === activeGroup) &&
    (!query || tensor.name.toLowerCase().includes(query) ||
      tensor.dtype.toLowerCase().includes(query) || tensor.group.toLowerCase().includes(query))
  );
  page = Math.max(0, Math.min(startPage, Math.ceil(filtered.length / pageSize) - 1));
  showPage();
  saveState();
}

function showGroups(savedGroup) {
  const counts = new Map();
  for (const { group } of checkpoint.tensors) counts.set(group, (counts.get(group) ?? 0) + 1);

  const ordered = [
    'Token embedding',
    ...[...counts.keys()].filter(name => name.startsWith('Block ')).sort(groups.compare),
    'Final norm',
    'Output projection',
    'Other'
  ].filter(name => counts.has(name));
  activeGroup = counts.has(savedGroup) ? savedGroup : '';

  const list = byId('groups');
  const buttons = ['', ...ordered].map(group => {
    const button = document.createElement('button');
    button.className = 'group';
    button.type = 'button';
    button.setAttribute('aria-pressed', String(group === activeGroup));
    button.setAttribute('aria-controls', 'tensors');
    const label = document.createElement('span');
    label.textContent = group || 'All tensors';
    const count = document.createElement('span');
    count.className = 'group-count';
    count.setAttribute('aria-hidden', 'true');
    count.textContent = format.format(counts.get(group) ?? checkpoint.tensors.length);
    button.append(label, count);
    button.addEventListener('click', () => {
      if (group === activeGroup) return;
      list.querySelector('[aria-pressed="true"]').setAttribute('aria-pressed', 'false');
      button.setAttribute('aria-pressed', 'true');
      activeGroup = group;
      filterTensors();
    });
    return button;
  });
  list.replaceChildren(...buttons);
}

function showCheckpoint(data) {
  checkpoint = data;
  byId('filename').textContent = data.name;
  if (data.scope) {
    byId('scope').textContent = data.scope;
    byId('scope').hidden = false;
  }
  byId('summary').replaceChildren(
    field('Tensors', format.format(data.tensors.length)),
    field('Stored tensor elements', format.format(BigInt(data.elements))),
    field('Stored tensor data', byteSize(data.bytes))
  );
  const config = Object.entries(data.config);
  byId('config').hidden = config.length === 0;
  byId('config-fields').replaceChildren(...config.map(([label, value]) =>
    field(label, typeof value === 'number' ? format.format(value) : String(value))
  ));
  if (data.warning) {
    byId('warning').textContent = data.warning;
    byId('warning').hidden = false;
  }
  const state = vscode.getState();
  byId('search').value = state?.query ?? '';
  showGroups(state?.group);
  selectTensor(data.tensors.find(tensor => tensor.name === state?.tensor));
  filterTensors(state?.page ?? 0);
  byId('explorer').hidden = false;
}

byId('search').addEventListener('input', () => filterTensors());
byId('previous').addEventListener('click', () => { page--; showPage(); saveState(); });
byId('next').addEventListener('click', () => { page++; showPage(); saveState(); });
window.addEventListener('message', ({ data: message }) => {
  if (message.type === 'checkpoint') showCheckpoint(message.data);
  if (message.type === 'error') {
    byId('error').textContent = 'Unable to open checkpoint. ' + message.message;
    byId('error').hidden = false;
  }
  byId('loading').hidden = true;
});
vscode.postMessage({ type: 'ready' });
