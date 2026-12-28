package com.zatikhoji.core.embedding;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import javax.sound.sampled.AudioFileFormat;
import javax.sound.sampled.AudioFormat;
import javax.sound.sampled.AudioInputStream;
import javax.sound.sampled.AudioSystem;
import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class AudioPreprocessorTest {

    @Test
    void readsWavAndComputes128BinLogMelSpectrogram(@TempDir Path tempDir) throws IOException {
        Path wavFile = tempDir.resolve("tone.wav");
        writeSineWaveWav(wavFile, 16_000, 1.0, 440.0);

        float[] pcm = AudioPreprocessor.readWavMono16k(wavFile);
        assertEquals(16_000, pcm.length);

        AudioPreprocessor.MelFeatures mel = AudioPreprocessor.toLogMelFeatures(pcm);
        assertEquals(1, mel.inputFeatures().length);
        assertTrue(mel.numFrames() >= 95, "1s audio at 10ms hop should produce ~99 frames");
        assertEquals(AudioPreprocessor.NUM_MEL_BINS, mel.inputFeatures()[0][0].length);
        assertTrue(mel.inputFeaturesMask()[0][0], "Valid frames should have mask=true");

        for (float val : mel.inputFeatures()[0][10]) {
            assertTrue(Float.isFinite(val), "Log-mel values must be finite");
        }
    }

    static void writeSineWaveWav(Path target, int sampleRate, double durationSeconds, double freqHz)
            throws IOException {
        int numSamples = (int) Math.round(sampleRate * durationSeconds);
        byte[] pcmBytes = new byte[numSamples * 2];
        for (int i = 0; i < numSamples; i++) {
            double sample = Math.sin(2.0 * Math.PI * freqHz * i / sampleRate) * 0.5;
            short s = (short) Math.round(sample * 32767.0);
            pcmBytes[i * 2] = (byte) (s & 0xFF);
            pcmBytes[i * 2 + 1] = (byte) ((s >> 8) & 0xFF);
        }
        AudioFormat format = new AudioFormat(sampleRate, 16, 1, true, false);
        try (AudioInputStream ais = new AudioInputStream(
                new ByteArrayInputStream(pcmBytes), format, numSamples)) {
            AudioSystem.write(ais, AudioFileFormat.Type.WAVE, target.toFile());
        }
    }
}
