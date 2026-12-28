package com.zatikhoji.core.ingestion.strategy;

import com.zatikhoji.core.config.IngestionConfig;
import com.zatikhoji.core.embedding.AudioPreprocessor;
import com.zatikhoji.core.ingestion.ChunkModality;
import com.zatikhoji.core.ingestion.DocumentChunk;
import com.zatikhoji.core.ingestion.FileMetadata;
import com.zatikhoji.util.MediaDecoder;

import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Set;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Time-segmented audio chunking strategy for {@code .wav}, {@code .mp3}, {@code .m4a},
 * {@code .aac}, {@code .ogg}, and {@code .flac}.
 * Splits audio into 30-second overlapping segments (5-second overlap) labeled with timestamps
 * such as {@code "00:30 – 01:00"}.
 */
public class AudioChunkingStrategy implements ChunkingStrategy {

    private static final Set<String> SUPPORTED = Set.of(".wav", ".mp3", ".m4a", ".aac", ".ogg", ".flac");
    static final int SEGMENT_SECONDS = 30;
    static final int OVERLAP_SECONDS = 5;

    @Override
    public boolean supports(String lowercaseExtension) {
        return SUPPORTED.contains(lowercaseExtension);
    }

    @Override
    public List<DocumentChunk> extractAndChunk(FileMetadata fileMetadata, IngestionConfig config) throws IOException {
        float[] pcm16k = MediaDecoder.decodeAudioToPcm16k(fileMetadata.filePath());
        List<DocumentChunk> chunks = new ArrayList<>();
        appendAudioSegments(chunks, new AtomicInteger(0), fileMetadata, pcm16k, null);
        return List.copyOf(chunks);
    }

    static void appendAudioSegments(
            List<DocumentChunk> target,
            AtomicInteger chunkIndexCounter,
            FileMetadata fileMetadata,
            float[] pcm16k,
            String labelSuffix
    ) {
        if (pcm16k == null || pcm16k.length == 0) {
            return;
        }
        Path normalized = fileMetadata.filePath().toAbsolutePath().normalize();
        String fileName = normalized.getFileName() != null
                ? normalized.getFileName().toString().replace('_', ' ').replace('-', ' ')
                : normalized.toString();

        int segmentSamples = SEGMENT_SECONDS * AudioPreprocessor.SAMPLE_RATE;
        int stepSamples = (SEGMENT_SECONDS - OVERLAP_SECONDS) * AudioPreprocessor.SAMPLE_RATE;

        int start = 0;
        while (start < pcm16k.length) {
            int end = Math.min(start + segmentSamples, pcm16k.length);
            if (end - start < AudioPreprocessor.SAMPLE_RATE / 4 && start > 0) {
                break; // skip tiny <0.25s trailing sliver
            }

            float[] slice = Arrays.copyOfRange(pcm16k, start, end);
            int startSec = start / AudioPreprocessor.SAMPLE_RATE;
            int endSec = Math.max(startSec + 1, (int) Math.ceil((double) end / AudioPreprocessor.SAMPLE_RATE));
            String timeRange = formatTimestamp(startSec) + " \u2013 " + formatTimestamp(endSec);
            String locationLabel = labelSuffix != null ? timeRange + " (" + labelSuffix + ")" : timeRange;

            int idx = chunkIndexCounter.getAndIncrement();
            target.add(new DocumentChunk(
                    normalized + "#" + idx,
                    fileMetadata.filePath(),
                    fileMetadata.rootPath(),
                    "Audio (" + timeRange + "): " + fileName,
                    idx,
                    fileMetadata.fileSize(),
                    fileMetadata.lastModifiedMillis(),
                    fileMetadata.sha256Hash(),
                    locationLabel,
                    ChunkModality.AUDIO,
                    null,
                    slice,
                    null
            ));

            if (end >= pcm16k.length) {
                break;
            }
            start += stepSamples;
        }
    }

    static String formatTimestamp(int totalSeconds) {
        int hours = totalSeconds / 3600;
        int minutes = (totalSeconds % 3600) / 60;
        int seconds = totalSeconds % 60;
        if (hours > 0) {
            return String.format("%d:%02d:%02d", hours, minutes, seconds);
        }
        return String.format("%02d:%02d", minutes, seconds);
    }
}
