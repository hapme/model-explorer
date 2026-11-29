const fs = require('node:fs/promises');
const vscode = require('vscode');
const { readCheckpoint } = require('./checkpoint');

const viewType = 'modelExplorer.checkpoint';
const indexViewType = 'modelExplorer.checkpointIndex';

function activate(context) {
  const media = vscode.Uri.joinPath(context.extensionUri, 'media');
  const template = fs.readFile(vscode.Uri.joinPath(media, 'inspector.html').fsPath, 'utf8');
  const provider = {
    openCustomDocument(uri) {
      return { uri, dispose() {} };
    },
    async resolveCustomEditor(document, panel) {
      const webview = panel.webview;
      webview.options = { enableScripts: true, localResourceRoots: [media] };
      const asset = name => webview.asWebviewUri(vscode.Uri.joinPath(media, name)).toString();
      const html = (await template)
        .replaceAll('{{source}}', webview.cspSource)
        .replace('{{style}}', asset('inspector.css'))
        .replace('{{script}}', asset('inspector.js'));
      const checkpoint = document.uri.scheme === 'file'
        ? readCheckpoint(document.uri.fsPath)
        : Promise.reject(new Error('Open a local SafeTensors checkpoint file.'));
      const result = checkpoint.then(
        data => ({ type: 'checkpoint', data }),
        error => ({ type: 'error', message: error.message })
      );
      const listener = webview.onDidReceiveMessage(async message => {
        if (message?.type === 'ready') await webview.postMessage(await result);
      });
      panel.onDidDispose(() => listener.dispose());
      webview.html = html;
    }
  };
  context.subscriptions.push(
    vscode.window.registerCustomEditorProvider(viewType, provider),
    vscode.window.registerCustomEditorProvider(indexViewType, provider),
    vscode.commands.registerCommand('modelExplorer.open', async () => {
      const files = await vscode.window.showOpenDialog({
        title: 'Model Explorer: Open Checkpoint',
        canSelectMany: false,
        filters: { 'SafeTensors files and indexes': ['safetensors', 'json'] },
        openLabel: 'Inspect checkpoint'
      });
      if (!files?.length) return;
      const uri = files[0];
      const filename = uri.path.toLowerCase();
      if (filename.endsWith('.safetensors.index.json')) {
        await vscode.commands.executeCommand('vscode.openWith', uri, indexViewType);
      } else if (filename.endsWith('.safetensors')) {
        await vscode.commands.executeCommand('vscode.openWith', uri, viewType);
      } else {
        await vscode.window.showErrorMessage('Choose a .safetensors file or a .safetensors.index.json index.');
      }
    })
  );
}

module.exports = { activate };
