import { Effect } from "../infrastructure/Effect.ts";

interface Input {
  textureReal: GPUTexture;
  textureImag: GPUTexture;
};

interface Output {
  textureReal: GPUTexture;
  textureImag: GPUTexture;
};

export class Cooker extends Effect<Input, Output> {
  private pipeline!: GPUComputePipeline;

  public override async init(device: GPUDevice, shaderCode: string): Promise<void> {
    await super.init(device, shaderCode);

    const module = device.createShaderModule({
      code: shaderCode
    });

    const compilationInfo = await module.getCompilationInfo();

    if (compilationInfo.messages.length > 0)
      throw new Error("error compiling shader");

    this.pipeline = device.createComputePipeline({
      layout: "auto",
      compute: {
        module,
        entryPoint: "cooker"
      }
    });
  }

  public run(input: Input): Output {
    const outputTextureReal = this.device.createTexture({
      label: "outputTextureReal",
      size: {
        width: input.textureReal.width,
        height: input.textureReal.height,
        depthOrArrayLayers: 1
      },
      format: "rgba32float",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC
    });

    const outputTextureImag = this.device.createTexture({
      label: "outputTextureImag",
      size: {
        width: input.textureImag.width,
        height: input.textureImag.height,
        depthOrArrayLayers: 1
      },
      format: "rgba32float",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC
    });

    const encoder = this.device.createCommandEncoder();

    const bindGroup = this.device.createBindGroup({
      layout: this.pipeline.getBindGroupLayout(0),
      entries: [
        {
          binding: 0,
          resource: input.textureReal
        },
        {
          binding: 1,
          resource: input.textureImag
        },
        {
          binding: 2,
          resource: outputTextureReal
        },
        {
          binding: 3,
          resource: outputTextureImag
        }
      ]
    });

    const pass = encoder.beginComputePass();

    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil(input.textureReal.width / 16), Math.ceil(input.textureReal.height / 16), 1);
    pass.end();
    
    this.device.queue.submit([encoder.finish()]);

    return {
      textureReal: outputTextureReal,
      textureImag: outputTextureImag
    };
  }
}