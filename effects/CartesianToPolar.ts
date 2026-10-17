import { Effect } from "../infrastructure/Effect.ts";
import { readFile } from "node:fs/promises";

interface Input {
  textureX: GPUTexture;
  textureY: GPUTexture;
};

interface Output {
  textureR: GPUTexture;
  textureTheta: GPUTexture;
};

export class CartesianToPolar extends Effect<Input, Output> {
  private pipeline!: GPUComputePipeline;

  public override async init(device: GPUDevice): Promise<void> {
    await super.init(device);

    const shaderCode = await readFile("./shaders/cartesianToPolar.wgsl", "utf8");
    
    const module = device.createShaderModule({
      code: shaderCode
    });

    this.pipeline = device.createComputePipeline({
      layout: "auto",
      compute: {
        module,
        entryPoint: "cartesian_to_polar"
      }
    });
  }

  public run(input: Input): Output {
    const outputTextureR = this.device.createTexture({
      label: "outputTextureR",
      size: {
        width: input.textureX.width,
        height: input.textureX.height,
        depthOrArrayLayers: 1
      },
      format: "rgba32float",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC
    });

    const outputTextureTheta = this.device.createTexture({
      label: "outputTextureTheta",
      size: {
        width: input.textureX.width,
        height: input.textureX.height,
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
          resource: input.textureX
        },
        {
          binding: 1,
          resource: input.textureY
        },
        {
          binding: 2,
          resource: outputTextureR
        },
        {
          binding: 3,
          resource: outputTextureTheta
        }
      ]
    });

    const pass = encoder.beginComputePass();

    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil(input.textureX.width / 16), Math.ceil(input.textureX.height / 16), 1);
    pass.end();
    
    this.device.queue.submit([encoder.finish()]);

    return {
      textureR: outputTextureR,
      textureTheta: outputTextureTheta
    };
  }
}