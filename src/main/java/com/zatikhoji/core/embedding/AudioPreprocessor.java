package com.zatikhoji.core.embedding;

import javax.sound.sampled.AudioFormat;
import javax.sound.sampled.AudioInputStream;
import javax.sound.sampled.AudioSystem;
import javax.sound.sampled.UnsupportedAudioFileException;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.file.Path;
import java.util.Objects;

/**
 * Pure-Java audio feature extractor matching {@code Gemma4AudioFeatureExtractor}:
 * 16 kHz mono PCM -> 128-bin HTK Log-Mel spectrogram (FFT 512, frame 320, hop 160, 0-8000 Hz).
 * Also includes a zero-dependency WAV reader.
 */
public final class AudioPreprocessor {

    public static final int SAMPLE_RATE = 16_000;
    public static final int NUM_MEL_BINS = 128;
    public static final int FFT_LENGTH = 512;
    public static final int FRAME_LENGTH = 320; // 20 ms at 16 kHz
    public static final int HOP_LENGTH = 160;   // 10 ms at 16 kHz
    public static final double MIN_FREQUENCY = 0.0;
    public static final double MAX_FREQUENCY = 8000.0;
    public static final double MEL_FLOOR = 0.001;

    private static final double[] HANN_WINDOW = buildHannWindow(FRAME_LENGTH);
    private static final double[][] MEL_FILTERBANK = buildMelFilterbank(
            SAMPLE_RATE, FFT_LENGTH, NUM_MEL_BINS, MIN_FREQUENCY, MAX_FREQUENCY);

    public record MelFeatures(
            float[][][] inputFeatures,
            boolean[][] inputFeaturesMask,
            int numFrames
    ) {
    }

    private AudioPreprocessor() {
    }

    /**
     * Reads a WAV file into 16 kHz mono PCM normalized to {@code [-1.0, 1.0]} using standard Java Sound.
     */
    public static float[] readWavMono16k(Path wavPath) throws IOException {
        Objects.requireNonNull(wavPath, "wavPath must not be null");
        try (AudioInputStream rawStream = AudioSystem.getAudioInputStream(wavPath.toFile())) {
            AudioFormat baseFormat = rawStream.getFormat();
            AudioFormat pcmFormat = new AudioFormat(
                    AudioFormat.Encoding.PCM_SIGNED,
                    baseFormat.getSampleRate(),
                    16,
                    baseFormat.getChannels(),
                    baseFormat.getChannels() * 2,
                    baseFormat.getSampleRate(),
                    false
            );
            try (AudioInputStream pcmStream = AudioSystem.getAudioInputStream(pcmFormat, rawStream)) {
                ByteArrayOutputStream baos = new ByteArrayOutputStream();
                byte[] buf = new byte[16 * 1024];
                int read;
                while ((read = pcmStream.read(buf)) != -1) {
                    baos.write(buf, 0, read);
                }
                byte[] bytes = baos.toByteArray();
                int channels = pcmFormat.getChannels();
                int totalFrames = bytes.length / (2 * channels);
                float[] mono = new float[totalFrames];

                for (int f = 0; f < totalFrames; f++) {
                    float sum = 0.0f;
                    for (int ch = 0; ch < channels; ch++) {
                        int idx = (f * channels + ch) * 2;
                        short sample = (short) ((bytes[idx] & 0xFF) | (bytes[idx + 1] << 8));
                        sum += sample / 32768.0f;
                    }
                    mono[f] = sum / channels;
                }

                float srcRate = pcmFormat.getSampleRate();
                if (Math.abs(srcRate - SAMPLE_RATE) < 1.0f) {
                    return mono;
                }
                return resampleLinear(mono, srcRate, SAMPLE_RATE);
            }
        } catch (UnsupportedAudioFileException e) {
            throw new IOException("Unsupported WAV audio format: " + wavPath, e);
        }
    }

    /**
     * Computes 128-bin Log-Mel spectrogram tensors for {@code audio_encoder_q4.onnx}:
     * {@code input_features [1, numFrames, 128]} and {@code input_features_mask [1, numFrames]}.
     */
    public static MelFeatures toLogMelFeatures(float[] pcm16k) {
        Objects.requireNonNull(pcm16k, "pcm16k must not be null");
        if (pcm16k.length < FRAME_LENGTH) {
            float[] padded = new float[FRAME_LENGTH];
            System.arraycopy(pcm16k, 0, padded, 0, pcm16k.length);
            pcm16k = padded;
        }

        int numFrames = 1 + (pcm16k.length - FRAME_LENGTH) / HOP_LENGTH;
        float[][][] features = new float[1][numFrames][NUM_MEL_BINS];
        boolean[][] mask = new boolean[1][numFrames];

        double[] real = new double[FFT_LENGTH];
        double[] imag = new double[FFT_LENGTH];
        int numSpecBins = FFT_LENGTH / 2 + 1;
        double[] powerSpectrum = new double[numSpecBins];

        for (int frameIdx = 0; frameIdx < numFrames; frameIdx++) {
            int start = frameIdx * HOP_LENGTH;
            for (int i = 0; i < FRAME_LENGTH; i++) {
                real[i] = pcm16k[start + i] * HANN_WINDOW[i];
                imag[i] = 0.0;
            }
            for (int i = FRAME_LENGTH; i < FFT_LENGTH; i++) {
                real[i] = 0.0;
                imag[i] = 0.0;
            }

            fftRadix2(real, imag);

            for (int k = 0; k < numSpecBins; k++) {
                powerSpectrum[k] = real[k] * real[k] + imag[k] * imag[k];
            }

            float[] melFrame = features[0][frameIdx];
            for (int m = 0; m < NUM_MEL_BINS; m++) {
                double[] filter = MEL_FILTERBANK[m];
                double energy = 0.0;
                for (int k = 0; k < numSpecBins; k++) {
                    if (filter[k] != 0.0) {
                        energy += powerSpectrum[k] * filter[k];
                    }
                }
                melFrame[m] = (float) Math.log(Math.max(energy, MEL_FLOOR));
            }
            // true = valid (unmasked) frame for Gemma 4 audio encoder
            mask[0][frameIdx] = true;
        }

        return new MelFeatures(features, mask, numFrames);
    }

    private static float[] resampleLinear(float[] input, float srcRate, float dstRate) {
        if (input.length == 0) {
            return input;
        }
        int outLen = Math.max(1, (int) Math.round(input.length * (dstRate / srcRate)));
        float[] output = new float[outLen];
        double ratio = (double) srcRate / dstRate;
        for (int i = 0; i < outLen; i++) {
            double srcPos = i * ratio;
            int idx0 = (int) Math.floor(srcPos);
            int idx1 = Math.min(idx0 + 1, input.length - 1);
            double frac = srcPos - idx0;
            output[i] = (float) (input[idx0] * (1.0 - frac) + input[idx1] * frac);
        }
        return output;
    }

    private static double[] buildHannWindow(int length) {
        double[] window = new double[length];
        for (int n = 0; n < length; n++) {
            window[n] = 0.5 - 0.5 * Math.cos((2.0 * Math.PI * n) / length);
        }
        return window;
    }

    private static double[][] buildMelFilterbank(
            int sampleRate,
            int fftLength,
            int numMelBins,
            double minFreq,
            double maxFreq
    ) {
        int numSpecBins = fftLength / 2 + 1;
        double minMel = hzToMelHtk(minFreq);
        double maxMel = hzToMelHtk(maxFreq);

        double[] melPoints = new double[numMelBins + 2];
        for (int i = 0; i < melPoints.length; i++) {
            melPoints[i] = minMel + (maxMel - minMel) * i / (numMelBins + 1);
        }

        double[] hzPoints = new double[melPoints.length];
        for (int i = 0; i < melPoints.length; i++) {
            hzPoints[i] = melToHzHtk(melPoints[i]);
        }

        double[][] filterbank = new double[numMelBins][numSpecBins];
        double binStep = (double) sampleRate / fftLength;

        for (int m = 0; m < numMelBins; m++) {
            double left = hzPoints[m];
            double center = hzPoints[m + 1];
            double right = hzPoints[m + 2];
            for (int k = 0; k < numSpecBins; k++) {
                double freq = k * binStep;
                if (freq >= left && freq <= center && center > left) {
                    filterbank[m][k] = (freq - left) / (center - left);
                } else if (freq > center && freq <= right && right > center) {
                    filterbank[m][k] = (right - freq) / (right - center);
                }
            }
        }
        return filterbank;
    }

    private static double hzToMelHtk(double hz) {
        return 2595.0 * Math.log10(1.0 + hz / 700.0);
    }

    private static double melToHzHtk(double mel) {
        return 700.0 * (Math.pow(10.0, mel / 2595.0) - 1.0);
    }

    private static void fftRadix2(double[] real, double[] imag) {
        int n = real.length;
        int j = 0;
        for (int i = 1; i < n; i++) {
            int bit = n >> 1;
            while ((j & bit) != 0) {
                j ^= bit;
                bit >>= 1;
            }
            j ^= bit;
            if (i < j) {
                double tr = real[i];
                real[i] = real[j];
                real[j] = tr;
                double ti = imag[i];
                imag[i] = imag[j];
                imag[j] = ti;
            }
        }

        for (int len = 2; len <= n; len <<= 1) {
            double angle = -2.0 * Math.PI / len;
            double wLenR = Math.cos(angle);
            double wLenI = Math.sin(angle);
            int half = len >> 1;
            for (int i = 0; i < n; i += len) {
                double wR = 1.0;
                double wI = 0.0;
                for (int k = 0; k < half; k++) {
                    double uR = real[i + k];
                    double uI = imag[i + k];
                    double vR = real[i + k + half] * wR - imag[i + k + half] * wI;
                    double vI = real[i + k + half] * wI + imag[i + k + half] * wR;
                    real[i + k] = uR + vR;
                    imag[i + k] = uI + vI;
                    real[i + k + half] = uR - vR;
                    imag[i + k + half] = uI - vI;
                    double nextWR = wR * wLenR - wI * wLenI;
                    wI = wR * wLenI + wI * wLenR;
                    wR = nextWR;
                }
            }
        }
    }
}
