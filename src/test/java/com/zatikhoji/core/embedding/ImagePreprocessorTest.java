package com.zatikhoji.core.embedding;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import javax.imageio.ImageIO;
import java.awt.Color;
import java.awt.Graphics2D;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class ImagePreprocessorTest {

    @Test
    void convertsImageToNormalizedNchwTensor(@TempDir Path tempDir) throws IOException {
        // Pure red 16x16 image
        BufferedImage img = new BufferedImage(16, 16, BufferedImage.TYPE_INT_RGB);
        Graphics2D g = img.createGraphics();
        g.setColor(Color.RED);
        g.fillRect(0, 0, 16, 16);
        g.dispose();

        Path png = tempDir.resolve("red.png");
        ImageIO.write(img, "png", png.toFile());

        BufferedImage loaded = ImagePreprocessor.loadImage(png);
        float[][][][] tensor = ImagePreprocessor.toNchwTensor(loaded, 8, 8);

        assertEquals(1, tensor.length);
        assertEquals(3, tensor[0].length);
        assertEquals(8, tensor[0][0].length);
        assertEquals(8, tensor[0][0][0].length);

        // Red = (255, 0, 0) -> (+1.0, -1.0, -1.0)
        assertEquals(1.0f, tensor[0][0][4][4], 1e-4f);
        assertEquals(-1.0f, tensor[0][1][4][4], 1e-4f);
        assertEquals(-1.0f, tensor[0][2][4][4], 1e-4f);
    }

    @Test
    void loadsGifAndTiffAndRegistersWebpReader(@TempDir Path tempDir) throws IOException {
        BufferedImage img = new BufferedImage(16, 16, BufferedImage.TYPE_INT_RGB);
        Graphics2D g = img.createGraphics();
        g.setColor(Color.BLUE);
        g.fillRect(0, 0, 16, 16);
        g.dispose();

        Path gif = tempDir.resolve("sample.gif");
        assertTrue(ImageIO.write(img, "gif", gif.toFile()));
        float[][][][] gifTensor = ImagePreprocessor.toNchwTensor(ImagePreprocessor.loadImage(gif), 8, 8);
        assertEquals(1.0f, gifTensor[0][2][4][4], 1e-4f);

        Path tiff = tempDir.resolve("sample.tiff");
        assertTrue(ImageIO.write(img, "tiff", tiff.toFile()));
        float[][][][] tiffTensor = ImagePreprocessor.toNchwTensor(ImagePreprocessor.loadImage(tiff), 8, 8);
        assertEquals(1.0f, tiffTensor[0][2][4][4], 1e-4f);

        assertTrue(ImageIO.getImageReadersByFormatName("webp").hasNext(),
                "TwelveMonkeys WebP ImageIO reader must be registered on classpath");
    }
}
