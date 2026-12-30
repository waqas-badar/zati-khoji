package com.zatikhoji.core.ingestion.strategy;

import com.zatikhoji.core.config.IngestionConfig;
import com.zatikhoji.core.ingestion.ChunkModality;
import com.zatikhoji.core.ingestion.DocumentChunk;
import com.zatikhoji.core.ingestion.FileMetadata;
import com.zatikhoji.util.MediaDecoder;

import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.BooleanSupplier;
import java.util.function.Consumer;

/**
 * Streaming time-segmented audio chunking strategy for {@code .wav}, {@code .mp3}, {@code .m4a},
 * {@code .aac}, {@code .ogg}, and {@code .flac}.
 * Streams 30-second overlapping segments (5-second overlap) directly from {@code ffmpeg pipe:1}
 * in constant memory, labeled with timestamps such as {@code "00:30 – 01:00"}.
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
        List<DocumentChunk> chunks = new ArrayList<>();
        extractAndStream(fileMetadata, config, () -> false, chunks::add);
        return List.copyOf(chunks);
    }

    @Override
    public void extractAndStream(
            FileMetadata fileMetadata,
            IngestionConfig config,
            BooleanSupplier isCancelled,
            Consumer<DocumentChunk> chunkConsumer
    ) throws IOException {
        double durationSec = MediaDecoder.probeDurationSeconds(fileMetadata.filePath());
        streamAudioTrack(fileMetadata, new AtomicInteger(0), null, durationSec, 0.0, 1.0, isCancelled, chunkConsumer);
    }

    static void streamAudioTrack(
            FileMetadata fileMetadata,
            AtomicInteger chunkIndexCounter,
            String labelSuffix,
            double durationSeconds,
            double progressOffset,
            double progressScale,
            BooleanSupplier isCancelled,
            Consumer<DocumentChunk> chunkConsumer
    ) throws IOException {
        Path normalized = fileMetadata.filePath().toAbsolutePath().normalize();
        String fileName = normalized.getFileName() != null
                ? normalized.getFileName().toString().replace('_', ' ').replace('-', ' ')
                : normalized.toString();

        MediaDecoder.streamAudioSegmentsPcm16k(
                fileMetadata.filePath(),
                SEGMENT_SECONDS,
                OVERLAP_SECONDS,
                isCancelled,
                (startSec, endSec, pcmSlice) -> {
                    String timeRange = formatTimestamp(startSec) + " \u2013 " + formatTimestamp(endSec);
                    String locationLabel = labelSuffix != null ? timeRange + " (" + labelSuffix + ")" : timeRange;
                    double progress = durationSeconds > 0
                            ? progressOffset + progressScale * Math.min(1.0, endSec / durationSeconds)
                            : -1.0;
                    int idx = chunkIndexCounter.getAndIncrement();
                    chunkConsumer.accept(new DocumentChunk(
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
                            pcmSlice,
                            null,
                            progress
                    ));
                }
        );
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
