import { Editor, type Monaco } from "@monaco-editor/react";
import "./App.css";
import { useRef, useState } from "react";
import cooker from "../../core/shaders/cooker.wgsl?raw";
import mocha from "@catppuccin/vscode/themes/mocha.json";

const handleEditorWillMount = (monaco: Monaco) => {
  monaco.editor.defineTheme("catppuccin-mocha", {
    base: "vs-dark",
    inherit: true,
    colors: mocha.colors,
    rules: Object.entries(mocha.semanticTokenColors).map(([token, { foreground }]) => ({ token, foreground }))
  });
};

function App() {
  const [code, setCode] = useState(cooker);
  const [fileUrl, setFileUrl] = useState<string | undefined>(undefined);
  const inputRef = useRef<HTMLInputElement>(null);

  const onFileChange = () => {
    const file = inputRef.current?.files?.[0];

    if (!file)
      return;

    setFileUrl(URL.createObjectURL(file));
  };

  const onClickRender = () => {

  };

  return (
    <main className="w-screen h-screen flex flex-row overflow-hidden bg-ctp-base">
      <div className="h-screen flex-col min-h-0 flex-1">
        <div className="h-full min-h-0 flex flex-col flex-1">
          <div className="flex-1 min-h-0 flex flex-col overflow-hidden">
            <div className="flex flex-row gap-2 p-1 bg-ctp-mantle">
              <h2>input</h2>
              <input
                type="file"
                ref={inputRef}
                onChange={onFileChange}
                hidden
              />
              <button onClick={() => inputRef.current?.click()}>+ upload file</button>
            </div>
            <div className="overflow-auto flex-1 flex flex-col justify-center">
              {
                fileUrl
                  ? <img src={fileUrl} />
                  : <div className="text-xs text-center cursor-default text-muted select-none">(no file selected)</div>
              }
            </div>
          </div>
          <div className="w-full border border-ctp-lavender h-0" />
          <div className="flex-1 min-h-0 flex flex-col overflow-hidden">
            <div className="flex flex-row gap-2 p-1 bg-ctp-mantle">
              <h2>output</h2>
              <button onClick={onClickRender}>render</button>
            </div>
            <div className="overflow-auto flex-1 flex flex-col justify-center">
              {
                false
                  // idk
                  ? <img /> 
                  : <div className="text-xs text-center cursor-default text-muted select-none">(nothing rendered)</div>
              }
            </div>
          </div>
        </div>
      </div>
      <div className="h-full border border-ctp-lavender w-0" />
      <div className="flex flex-col flex-1">
        <div className="p-1 bg-ctp-mantle">
          <h2>image cooker editor</h2>
          <sub>
            this code runs after the FFT but before the iFFT; it's where the weird distortion happens.  
          </sub>
        </div>
        <Editor
          className="flex-1"
          language="wgsl"
          theme="catppuccin-mocha"
          value={code}
          onChange={value => setCode(value ?? "")}
          beforeMount={handleEditorWillMount}
        />
      </div>
    </main>
  );
}

export default App;
