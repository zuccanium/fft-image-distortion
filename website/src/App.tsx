import { Editor, type Monaco } from "@monaco-editor/react";
import "./App.css";
import { useEffect, useMemo, useRef, useState } from "react";
import cooker from "../../core/shaders/cooker.wgsl?raw";
import mocha from "@catppuccin/vscode/themes/mocha.json";
import { initWebgpu, runShaders, type WebgpuState } from "./lib/shaderRunner";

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
  const [file, setFile] = useState<File>();
  const inputRef = useRef<HTMLInputElement>(null);
  const realCanvasRef = useRef<HTMLCanvasElement>(null);
  const imagCanvasRef = useRef<HTMLCanvasElement>(null);
  const [webgpuState, setWebgpuState] = useState<WebgpuState>();
  const [startedWebgpuInit, setStartedWebgpuInit] = useState<boolean>();
  const [renderedAnything, setRenderedAnything] = useState<boolean>(false);

  const fileUrl = useMemo(() => {
    return file
      ? URL.createObjectURL(file)
      : null;
  }, [file]);

  useEffect(() => {
    if (startedWebgpuInit)
      return;

    setStartedWebgpuInit(true);

    (async () => {
      if (!realCanvasRef?.current || !imagCanvasRef?.current)
        return;

      setWebgpuState(await initWebgpu(realCanvasRef.current, imagCanvasRef.current));

      console.log("webgpu init done!");
    })();
  }, []);

  const onFileChange = () => {
    const file = inputRef.current?.files?.[0];

    if (!file)
      return;

    setFile(file);
  };

  const onClickRender = () => {
    if (!file)
      throw new Error("no file");
    
    if (!webgpuState)
      throw new Error("no webgpu");

    runShaders(file, code, webgpuState);
    setRenderedAnything(true);
  };

  return (
    <main className="w-screen h-screen grid grid-cols-2 overflow-hidden bg-ctp-lavender gap-border">
      <div className="h-screen flex-col min-h-0">
        <div className="h-full min-h-0 grid grid-rows-2 bg-ctp-lavender gap-border flex-1">
          {/* input area */}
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
            <div className="overflow-auto flex-1 flex flex-col justify-center bg-ctp-base">
              {
                fileUrl
                  ? (
                    <div className="flex-1 min-w-0 min-h-0 flex justify-center items-center">
                      <img src={fileUrl} className="max-h-full max-w-full object-contain" />
                    </div>
                  )
                  : <div className="text-xs text-center cursor-default text-muted select-none">(no file selected)</div>
              }
            </div>
          </div>

          {/* output area */}
          <div className="flex-1 min-h-0 flex flex-col">
            <div className="flex flex-row gap-2 p-1 bg-ctp-mantle">
              <h2>output</h2>
              <button onClick={onClickRender}>render</button>
            </div>
            <div className="flex-1 min-h-0">
              <div className="grid grid-cols-2 min-h-0 min-w-0 h-full bg-ctp-lavender gap-border">
                {/* real area */}
                <div className="min-w-0 min-h-0 overflow-hidden bg-ctp-base flex flex-col">
                  <div className="bg-ctp-surface0 text-center">
                    <h3>real</h3>
                  </div>
                  {
                    !renderedAnything
                      ? <div className="text-xs cursor-default text-muted select-none flex items-center justify-center h-full">(nothing rendered)</div>
                      : null
                  }
                  <div className="flex-1 min-w-0 min-h-0 flex justify-center items-center" hidden={!renderedAnything}>
                    <canvas ref={realCanvasRef} className="max-h-full max-w-full object-contain" />
                  </div>
                </div>

                {/* imag area */}
                <div className="min-w-0 min-h-0 overflow-hidden bg-ctp-base flex flex-col">
                  <div className="bg-ctp-surface0 text-center">
                    <h3>imag</h3>
                  </div>
                  {
                    !renderedAnything
                      ? <div className="text-xs cursor-default text-muted select-none flex items-center justify-center h-full">(nothing rendered)</div>
                      : null
                  }
                  <div className="flex-1 min-w-0 min-h-0 flex justify-center items-center" hidden={!renderedAnything}>
                    <canvas ref={imagCanvasRef} className="max-h-full max-w-full object-contain" />
                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* editor area */}
      <div className="flex flex-col bg-ctp-base">
        <div className="p-1 bg-ctp-mantle">
          <h2>image cooker editor</h2>
          <sub>
            this code runs after the FFT but before the iFFT; it's where the weird distortion happens.  
          </sub>
        </div>
        <Editor
          className="w-[50%]"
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
