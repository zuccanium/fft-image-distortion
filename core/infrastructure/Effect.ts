export abstract class Effect<TInput, TOutput> {
  protected device!: GPUDevice;
  
  /**
   * load shaders and the like
   */
  public async init(device: GPUDevice, _shaderCode: string): Promise<void> {
    this.device = device;
  }

  /**
   * do weird stuff to the input
   * @param input input
   */
  public abstract run(input: TInput): TOutput;
}