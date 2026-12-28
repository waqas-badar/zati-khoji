package com.zatikhoji.core.embedding;

import javax.imageio.ImageIO;
import java.awt.Color;
import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Path;
import java.util.Objects;

/**
 * Pure-Java image loading and tensor preprocessing for EmbeddingGemma 2's Vision ONNX encoder
 * (Gemma 4 patchified vision format: 16x16 RGB patches rescaled to {@code [0.0, 1.0]}
 * with 2D {@code (x, y)} patch position IDs).
 */
public final class ImagePreprocessor {

    /**
     * 384 x 384 = 24 x 24 patches of 16x16 pixels (divisible by pooling_kernel_size = 3 -> 64 soft tokens).
     */
    public static final int DEFAULT_VISION_SIZE = 384;
    public static final int PATCH_SIZE = 16;
    public static final int PATCH_DIM = PATCH_SIZE * PATCH_SIZE * 3; // 768

    public record PatchifiedImage(
            float[][][] pixelValues,
            long[][][] pixelPositionIds,
            int numPatches
    ) {
    }

    private ImagePreprocessor() {
    }

    public static BufferedImage loadImage(Path imagePath) throws IOException {
        Objects.requireNonNull(imagePath, "imagePath must not be null");
        BufferedImage image = ImageIO.read(imagePath.toFile());
        if (image == null) {
            throw new IOException("Unsupported or unreadable image file: " + imagePath);
        }
        return image;
    }

    /**
     * Resizes {@code source} to {@code targetHeight x targetWidth} (multiples of 16),
     * rescales RGB pixels to {@code [0.0, 1.0]}, and packs them into Gemma 4 patch tensors:
     * {@code pixel_values [1, numPatches, 768]} and {@code pixel_position_ids [1, numPatches, 2]}.
     */
    public static PatchifiedImage toPatchTensors(BufferedImage source, int targetHeight, int targetWidth) {
        Objects.requireNonNull(source, "source must not be null");
        if (targetHeight <= 0 || targetWidth <= 0
                || targetHeight % PATCH_SIZE != 0 || targetWidth % PATCH_SIZE != 0) {
            throw new IllegalArgumentException(
                    "targetHeight and targetWidth must be positive multiples of " + PATCH_SIZE);
        }

        BufferedImage resized = resizeToRgb(source, targetWidth, targetHeight);

        int gridH = targetHeight / PATCH_SIZE;
        int gridW = targetWidth / PATCH_SIZE;
        int numPatches = gridH * gridW;

        float[][][] pixelValues = new float[1][numPatches][PATCH_DIM];
        long[][][] positionIds = new long[1][numPatches][2];

        int patchIdx = 0;
        for (int py = 0; py < gridH; py++) {
            for (int px = 0; px < gridW; px++) {
                positionIds[0][patchIdx][0] = px;
                positionIds[0][patchIdx][1] = py;

                float[] patch = pixelValues[0][patchIdx];
                int offset = 0;
                int startY = py * PATCH_SIZE;
                int startX = px * PATCH_SIZE;
                for (int dy = 0; dy < PATCH_SIZE; dy++) {
                    for (int dx = 0; dx < PATCH_SIZE; dx++) {
                        int rgb = resized.getRGB(startX + dx, startY + dy);
                        patch[offset++] = ((rgb >> 16) & 0xFF) / 255.0f;
                        patch[offset++] = ((rgb >> 8) & 0xFF) / 255.0f;
                        patch[offset++] = (rgb & 0xFF) / 255.0f;
                    }
                }
                patchIdx++;
            }
        }

        return new PatchifiedImage(pixelValues, positionIds, numPatches);
    }

    /**
     * Converts {@code source} to an RGB {@code [1, 3, targetHeight, targetWidth]} float tensor
     * normalized to {@code [-1.0, 1.0]} (kept for generic NCHW vision encoders).
     */
    public static float[][][][] toNchwTensor(BufferedImage source, int targetHeight, int targetWidth) {
        Objects.requireNonNull(source, "source must not be null");
        if (targetHeight <= 0 || targetWidth <= 0) {
            throw new IllegalArgumentException("targetHeight and targetWidth must be positive");
        }

        BufferedImage resized = resizeToRgb(source, targetWidth, targetHeight);
        float[][][][] tensor = new float[1][3][targetHeight][targetWidth];
        for (int y = 0; y < targetHeight; y++) {
            for (int x = 0; x < targetWidth; x++) {
                int rgb = resized.getRGB(x, y);
                int r = (rgb >> 16) & 0xFF;
                int g = (rgb >> 8) & 0xFF;
                int b = rgb & 0xFF;

                tensor[0][0][y][x] = (r / 255.0f - 0.5f) / 0.5f;
                tensor[0][1][y][x] = (g / 255.0f - 0.5f) / 0.5f;
                tensor[0][2][y][x] = (b / 255.0f - 0.5f) / 0.5f;
            }
        }
        return tensor;
    }

    private static BufferedImage resizeToRgb(BufferedImage source, int targetWidth, int targetHeight) {
        BufferedImage resized = new BufferedImage(targetWidth, targetHeight, BufferedImage.TYPE_INT_RGB);
        Graphics2D g2d = resized.createGraphics();
        try {
            g2d.setColor(Color.WHITE);
            g2d.fillRect(0, 0, targetWidth, targetHeight);
            g2d.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BICUBIC);
            g2d.setRenderingHint(RenderingHints.KEY_RENDERING, RenderingHints.VALUE_RENDER_QUALITY);
            g2d.drawImage(source, 0, 0, targetWidth, targetHeight, null);
        } finally {
            g2d.dispose();
        }
        return resized;
    }
}
