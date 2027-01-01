import { Editor, type Monaco } from "@monaco-editor/react";
import "./App.css";
import { useEffect, useMemo, useRef, useState } from "react";
import cooker from "../../core/shaders/cooker.wgsl?raw";
import mocha from "@catppuccin/vscode/themes/mocha.json";
import { destroyWebgpu, initWebgpu, runShaders, type WebgpuState } from "./lib/shaderRunner";
import { toast, Toaster, useSonner } from "sonner";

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
  const [webgpuState, setWebgpuState] = useState<WebgpuState>();
  const [startedWebgpuInit, setStartedWebgpuInit] = useState<boolean>();
  const [realImageUri, setRealImageUri] = useState<string | null>(null);
  const [imagImageUri, setImagImageUri] = useState<string | null>(null);

  const inputRef = useRef<HTMLInputElement>(null);

  const fileUrl = useMemo(() => {
    return file
      ? URL.createObjectURL(file)
      : null;
  }, [file]);

  useEffect(() => {
    if (startedWebgpuInit)
      return;

    setStartedWebgpuInit(true);

    let state: WebgpuState | null = null;

    (async () => {
      state = await initWebgpu();

      setWebgpuState(state);

      console.log("webgpu init done!");
    })();
    
    return () => {
      if (state)
        destroyWebgpu(state);
    };
  }, []);

  const onFileChange = () => {
    const file = inputRef.current?.files?.[0];

    if (!file)
      return;

    setFile(file);
  };

  const onClickRender = async () => {
    if (!file) {
      toast.error("no file!");

      return;
    }
    
    if (!webgpuState) {
      toast.error("webgpu not initialized (this should never happen!!!)");
  
      return;
    }

    try {
      const { realUri, imagUri } = await runShaders(file, code, webgpuState);
  
      setRealImageUri(realUri);
      setImagImageUri(imagUri);
    } catch (e) {
      toast.error(e + "");
    }
  };

  return (
    <>
      <Toaster visibleToasts={100} />
      <main className="w-full h-screen grid grid-rows-2 lg:grid-cols-2 lg:grid-rows-1 overflow-hidden bg-ctp-lavender gap-border">
        {/* input/output area */}
        <div className="flex-col min-h-0">
          <div className="h-full min-h-0 grid grid-rows-2 bg-ctp-lavender gap-border flex-1">
            {/* input area */}
            <div className="flex-1 min-h-0 flex flex-col overflow-hidden">
              <div className="bg-ctp-mantle p-1">
                <div className="flex flex-row gap-2">
                  <h2>input</h2>
                  <input
                    type="file"
                    ref={inputRef}
                    onChange={onFileChange}
                    hidden
                  />
                  <button onClick={() => inputRef.current?.click()}>+ upload file</button>
                </div>
                <sub>know that if the image is large enough it'll probably break!</sub>
              </div>
              <div className="overflow-auto flex-1 flex flex-col justify-center bg-ctp-base">
                {
                  fileUrl
                    ? (
                      <div className="flex-1 min-w-0 min-h-0 flex justify-center items-center">
                        <img src={fileUrl} className="max-h-full max-w-full object-contain" />
                      </div>
                    )
                    : <div className="text-xs text-center text-muted select-none">(no file selected)</div>
                }
              </div>
            </div>

            {/* output area */}
            <div className="flex-1 min-h-0 flex flex-col">
              <div className="bg-ctp-mantle p-1">
                <div className="flex flex-row gap-2">
                  <h2>output</h2>
                  <button onClick={onClickRender}>render</button>
                </div>
                <sub>right click -{'>'} open image new tab for a larger view.</sub>
              </div>
              <div className="flex-1 min-h-0">
                <div className="grid grid-cols-2 min-h-0 min-w-0 h-full bg-ctp-lavender gap-border">
                  {/* real area */}
                  <div className="min-w-0 min-h-0 overflow-hidden bg-ctp-base flex flex-col">
                    <div className="bg-ctp-surface0 text-center select-none">
                      <h3>real</h3>
                    </div>
                    {
                      realImageUri
                        ? (
                          <div className="flex-1 min-w-0 min-h-0 flex justify-center items-center">
                            <img src={realImageUri} className="max-h-full max-w-full object-contain" />
                          </div>
                        )
                        : <div className="text-xs text-muted select-none flex items-center justify-center h-full">(nothing rendered)</div>
                    }
                    
                  </div>

                  {/* imag area */}
                  <div className="min-w-0 min-h-0 overflow-hidden bg-ctp-base flex flex-col">
                    <div className="bg-ctp-surface0 text-center select-none">
                      <h3>imag</h3>
                    </div>
                    {
                      imagImageUri
                        ? (
                          <div className="flex-1 min-w-0 min-h-0 flex justify-center items-center">
                            <img src={imagImageUri} className="max-h-full max-w-full object-contain" />
                          </div>
                        )
                        : <div className="text-xs text-muted select-none flex items-center justify-center h-full">(nothing rendered)</div>
                    }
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
            language="wgsl"
            theme="catppuccin-mocha"
            value={code}
            onChange={value => setCode(value ?? "")}
            beforeMount={handleEditorWillMount}
          />
        </div>
      </main>
    </>
  );
}

export default App;
