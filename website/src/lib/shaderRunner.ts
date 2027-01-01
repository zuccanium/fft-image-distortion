import { FourierTransform } from "../../../core/effects/FourierTransform.ts";
import { Cooker } from "../../../core/effects/Cooker.ts";
import fourierTransformCode from "../../../core/shaders/fft.wgsl?raw";
import blit from "../shaders/blit.wgsl?raw";
import { toast } from "sonner";

export interface WebgpuState {
  adapter: GPUAdapter;
  device: GPUDevice;
  blitPipeline: GPURenderPipeline;
  blitPipelineLayout: GPUPipelineLayout;
  blitBindGroupLayout: GPUBindGroupLayout;
  fourierTransform: FourierTransform;
  realCanvas: HTMLCanvasElement;
  realOffscreen: OffscreenCanvas;
  realContext: GPUCanvasContext;
  imagCanvas: HTMLCanvasElement;
  imagOffscreen: OffscreenCanvas;
  imagContext: GPUCanvasContext;
  sampler: GPUSampler;
}

export async function initWebgpu(): Promise<WebgpuState> {
  const adapter = await navigator.gpu.requestAdapter({});

  if (!adapter)
    throw new Error("no adapter");

  const limit = 1024 * 1024 * 1024;

  console.log(adapter.limits.maxBindGroups)

  const device = await adapter.requestDevice({
    requiredLimits: {
      maxBufferSize: limit,
      maxStorageBufferBindingSize: limit,
      maxComputeWorkgroupStorageSize: 49152,
      maxBindGroups: 4
    },
  });

  if (!device)
    throw new Error("no device");

  device.addEventListener("uncapturederror", e => {
    toast(e.error.message);
  });
  
  const fourierTransform = new FourierTransform();

  fourierTransform.init(device, fourierTransformCode);

  const blitShaderModule = device.createShaderModule({
    code: blit,
  });

  const presentationFormat = navigator.gpu.getPreferredCanvasFormat()

  const blitBindGroupLayout = device.createBindGroupLayout({
    entries: [
      {
        binding: 0,
        visibility: GPUShaderStage.FRAGMENT,
        sampler: {
          type: "non-filtering"
        }
      },
      {
        binding: 1,
        visibility: GPUShaderStage.FRAGMENT,
        texture: {
          sampleType: "unfilterable-float"
        }
      }
    ]
  });

  const blitPipelineLayout = device.createPipelineLayout({
    bindGroupLayouts: [blitBindGroupLayout]
  });

  const blitPipeline = device.createRenderPipeline({
    layout: blitPipelineLayout,
    vertex: {
      module: blitShaderModule
    },
    fragment: {
      module: blitShaderModule,
      targets: [{ format: presentationFormat }]
    },
  });

  function createCanvas(): [HTMLCanvasElement, GPUCanvasContext, OffscreenCanvas] {
    const canvas = document.createElement("canvas");

    canvas.hidden = true;

    document.body.append(canvas);

    const offscreen = canvas.transferControlToOffscreen();
    const context = offscreen.getContext("webgpu");
  
    if (!context)
      throw new Error("failed to get context!!!");

    context?.configure({
      device,
      format: presentationFormat,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC
    });

    return [canvas, context, offscreen];
  }

  const [realCanvas, realContext, realOffscreen] = createCanvas();
  const [imagCanvas, imagContext, imagOffscreen] = createCanvas();

  const sampler = device.createSampler({
    addressModeU: "repeat",
    addressModeV: "repeat",
    magFilter: "nearest",
  });

  return {
    adapter,
    device,
    blitPipeline,
    blitPipelineLayout,
    blitBindGroupLayout,
    fourierTransform,
    realCanvas,
    realOffscreen,
    realContext,
    imagCanvas,
    imagOffscreen,
    imagContext,
    sampler
  };
}

export async function destroyWebgpu(state: WebgpuState) {
  state.device.destroy();
  
  document.body.removeChild(state.realCanvas);
  state.realContext.unconfigure();
  
  document.body.removeChild(state.imagCanvas);
  state.imagContext.unconfigure();

  console.log("destroyed webgpu")
}

export async function runShaders(
  file: File,
  cookerCode: string,
  {
    device,
    blitPipeline,
    blitBindGroupLayout,
    fourierTransform,
    realOffscreen,
    realContext,
    imagOffscreen,
    imagContext,
    sampler
  }: WebgpuState
): Promise<{ realUri: string, imagUri: string }> {
  const bitmap = await createImageBitmap(file);
  
  const texture = device.createTexture({
    format: "rgba8unorm",
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC | GPUTextureUsage.RENDER_ATTACHMENT,
    size: {
      width: bitmap.width,
      height: bitmap.height,
      depthOrArrayLayers: 1
    }
  })
  
  device.queue.copyExternalImageToTexture({ source: bitmap }, { texture }, { width: bitmap.width, height: bitmap.height });
  
  const cooker = new Cooker();

  await cooker.init(device, cookerCode);

  const blackTexture = device.createTexture({
    format: "rgba8unorm",
    usage: GPUTextureUsage.COPY_SRC | GPUTextureUsage.TEXTURE_BINDING,
    size: {
      width: texture.width,
      height: texture.height,
      depthOrArrayLayers: 1
    }
  });

  const { realTexture: freqRealTexture, imagTexture: freqImagTexture } = fourierTransform.run({
    realTexture: texture,
    imagTexture: blackTexture,
    inverse: false
  });
  
  const { textureReal: textureCookedReal, textureImag: textureCookedImag } = cooker.run({
    textureReal: freqRealTexture,
    textureImag: freqImagTexture
  });

  const { realTexture: timeRealTexture, imagTexture: timeImagTexture } = fourierTransform.run({
    realTexture: textureCookedReal,
    imagTexture: textureCookedImag,
    inverse: true
  });

  realOffscreen.width = texture.width;
  realOffscreen.height = texture.height;
  imagOffscreen.width = texture.width;
  imagOffscreen.height = texture.height;

  const encoder = device.createCommandEncoder();
  
  function outputOnCanvas(context: GPUCanvasContext, texture: GPUTexture) {
    const pass = encoder.beginRenderPass({
      colorAttachments: [{
        clearValue: [0, 0, 1, 1],
        loadOp: "clear",
        storeOp: "store",
        view: context?.getCurrentTexture().createView()
      }]
    });
    
    const bindGroup = device.createBindGroup({
      layout: blitBindGroupLayout,
      entries: [
        {
          binding: 0,
          resource: sampler
        },
        {
          binding: 1,
          resource: texture
        }
      ]
    });

    pass.setPipeline(blitPipeline);
    pass.setBindGroup(0, bindGroup);
    pass.draw(6);
    pass.end();
  }

  outputOnCanvas(realContext, timeRealTexture);
  outputOnCanvas(imagContext, timeImagTexture);

  const commandBuffer = encoder.finish();

  device.queue.submit([commandBuffer]);

  async function readUri(offscreen: OffscreenCanvas) {
    const blob = await offscreen.convertToBlob({
      quality: 0.92,
      type: "image/png"
    });

    return URL.createObjectURL(blob);
  }

  const [realUri, imagUri] = await Promise.all<string>([readUri(realOffscreen), readUri(imagOffscreen)]);

  return {
    realUri,
    imagUri
  };
}