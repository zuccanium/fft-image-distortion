import { Effect } from "../infrastructure/Effect.ts";
import { readFile } from "node:fs/promises";

interface Input {
  texture: GPUTexture;
  offset1: [number, number];
  offset2: [number, number];
};

interface Output {
  texture: GPUTexture;
};

export class Offset extends Effect<Input, Output> {
  private pipeline!: GPUComputePipeline;

  public override async init(device: GPUDevice): Promise<void> {
    await super.init(device);

    const shaderCode = await readFile("./shaders/offset.wgsl", "utf8");
    
    const module = device.createShaderModule({
      code: shaderCode
    });

    this.pipeline = device.createComputePipeline({
      layout: "auto",
      compute: {
        module,
        entryPoint: "offset"
      }
    });
  }

  public run(input: Input): Output {
    const outputTexture = this.device.createTexture({
      label: "outputRealTexture",
      size: {
        width: input.texture.width,
        height: input.texture.height,
        depthOrArrayLayers: 1
      },
      format: "rgba32float",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC
    });

    const uniformsBuffer = this.device.createBuffer({
      label: "uniformsBuffer",
      size: 2 * 2 * 4,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.UNIFORM
    });

    const uniforms = new Int32Array([
      ...input.offset1,
      ...input.offset2
    ]);

    this.device.queue.writeBuffer(uniformsBuffer, 0, uniforms);

    const encoder = this.device.createCommandEncoder();

    const bindGroup = this.device.createBindGroup({
      layout: this.pipeline.getBindGroupLayout(0),
      entries: [
        {
          binding: 0,
          resource: uniformsBuffer
        },
        {
          binding: 1,
          resource: input.texture
        },
        {
          binding: 2,
          resource: outputTexture
        }
      ]
    });

    const pass = encoder.beginComputePass();

    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil(input.texture.width / 16), Math.ceil(input.texture.height / 16), 1);
    pass.end();
    
    this.device.queue.submit([encoder.finish()]);

    return {
      texture: outputTexture
    };
  }
}