type Weights = { first: number; values: number[] };

function axisWeights(length: number, start: number, side: number, size: number): Weights[] {
  const step = side / size;
  const radius = Math.max(1, step);
  return Array.from({ length: size }, (_, out) => {
    const center = start + (out + 0.5) * step;
    const first = Math.max(0, Math.ceil(center - radius - 0.5));
    const end = Math.min(length, Math.floor(center + radius + 0.5));
    const values = Array.from({ length: end - first }, (_, i) =>
      Math.max(0, 1 - Math.abs(first + i + 0.5 - center) / radius));
    const total = values.reduce((sum, value) => sum + value, 0);
    return { first, values: values.map((value) => value / total) };
  });
}

// Match Pillow's bilinear footprint when reducing a large upload.
export function centerSquare(image: HTMLImageElement, size: number): Uint8ClampedArray {
  const width = image.naturalWidth;
  const height = image.naturalHeight;
  const side = Math.min(width, height);
  const xWeights = axisWeights(width, (width - side) / 2, side, size);
  const yWeights = axisWeights(height, (height - side) / 2, side, size);
  const x = xWeights[0].first;
  const y = yWeights[0].first;
  const lastX = xWeights[xWeights.length - 1];
  const lastY = yWeights[yWeights.length - 1];
  const cropWidth = lastX.first + lastX.values.length - x;
  const cropHeight = lastY.first + lastY.values.length - y;
  const canvas = document.createElement("canvas");
  canvas.width = cropWidth;
  canvas.height = cropHeight;
  const context = canvas.getContext("2d", { willReadFrequently: true });
  if (!context) throw new Error("Tarayıcı görüntüyü hazırlayamadı.");
  context.drawImage(image, x, y, cropWidth, cropHeight, 0, 0, cropWidth, cropHeight);
  const source = context.getImageData(0, 0, cropWidth, cropHeight).data;
  const horizontal = new Uint8ClampedArray(cropHeight * size * 4);
  const output = new Uint8ClampedArray(size * size * 4);

  for (let row = 0; row < cropHeight; row++) {
    for (const [column, { first, values }] of xWeights.entries()) {
      const input = (row * cropWidth + first - x) * 4;
      const pixel = (row * size + column) * 4;
      for (let channel = 0; channel < 4; channel++) {
        let value = 0;
        for (let i = 0; i < values.length; i++) value += source[input + i * 4 + channel] * values[i];
        horizontal[pixel + channel] = value;
      }
    }
  }
  for (const [row, { first, values }] of yWeights.entries()) {
    for (let column = 0; column < size; column++) {
      const input = ((first - y) * size + column) * 4;
      const pixel = (row * size + column) * 4;
      for (let channel = 0; channel < 4; channel++) {
        let value = 0;
        for (let i = 0; i < values.length; i++) value += horizontal[input + i * size * 4 + channel] * values[i];
        output[pixel + channel] = value;
      }
    }
  }
  return output;
}
