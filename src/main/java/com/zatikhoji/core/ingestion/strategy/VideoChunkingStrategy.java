package com.zatikhoji.core.ingestion.strategy;

import com.zatikhoji.core.config.IngestionConfig;
import com.zatikhoji.core.ingestion.ChunkModality;
import com.zatikhoji.core.ingestion.DocumentChunk;
import com.zatikhoji.core.ingestion.FileMetadata;
import com.zatikhoji.util.MediaDecoder;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.BooleanSupplier;
import java.util.function.Consumer;

/**
 * Streaming multimodal video chunking strategy for {@code .mp4}, {@code .mkv}, {@code .mov},
 * {@code .webm}, and {@code .avi}.
 * Uses adaptive keyframe sampling based on total video duration ({@code <=1m: 1s}, {@code 1-10m: 5s},
 * {@code 10-60m: 15s}, {@code >60m: 30s}) streamed directly via {@code ffmpeg pipe:1} alongside
 * the full spoken audio track in constant memory.
 */
public class VideoChunkingStrategy implements ChunkingStrategy {

    private static final Logger LOGGER = LoggerFactory.getLogger(VideoChunkingStrategy.class);

    private static final Set<String> SUPPORTED = Set.of(".mp4", ".mkv", ".mov", ".webm", ".avi");
    private static final int FRAMES_PER_CLIP = 6;

    @Override
    public boolean supports(String lowercaseExtension) {
        return SUPPORTED.contains(lowercaseExtension);
    }

    /**
     * Selects the adaptive visual keyframe sampling interval (in seconds) based on video duration:
     * <ul>
     *   <li>{@code <= 1 min}: 1 frame every 1 second</li>
     *   <li>{@code 1–10 min}: 1 frame every 5 seconds</li>
     *   <li>{@code 10–60 min}: 1 frame every 15 seconds</li>
     *   <li>{@code > 60 min}: 1 frame every 30 seconds</li>
     * </ul>
     */
    public static double keyframeIntervalForDuration(double durationSeconds) {
        if (durationSeconds <= 0) {
            return 5.0; // safe default if duration could not be probed
        }
        if (durationSeconds <= 60.0) {
            return 1.0;
        }
        if (durationSeconds <= 600.0) {
            return 5.0;
        }
        if (durationSeconds <= 3600.0) {
            return 15.0;
        }
        return 30.0;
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
        Path normalized = fileMetadata.filePath().toAbsolutePath().normalize();
        String fileName = normalized.getFileName() != null
                ? normalized.getFileName().toString().replace('_', ' ').replace('-', ' ')
                : normalized.toString();

        AtomicInteger chunkIndexCounter = new AtomicInteger(0);
        double durationSec = MediaDecoder.probeDurationSeconds(fileMetadata.filePath());
        double intervalSec = keyframeIntervalForDuration(durationSec);

        // 1. Stream visual keyframe clips directly from ffmpeg pipe:1
        if (!isCancelled.getAsBoolean()) {
            try {
                MediaDecoder.streamVideoKeyframeClips(
                        fileMetadata.filePath(),
                        intervalSec,
                        FRAMES_PER_CLIP,
                        isCancelled,
                        (startSec, endSec, frames) -> {
                            String timeRange = AudioChunkingStrategy.formatTimestamp(startSec)
                                    + " \u2013 " + AudioChunkingStrategy.formatTimestamp(endSec);
                            double progress = durationSec > 0
                                    ? 0.5 * Math.min(1.0, endSec / durationSec)
                                    : -1.0;
                            int idx = chunkIndexCounter.getAndIncrement();
                            chunkConsumer.accept(new DocumentChunk(
                                    normalized + "#" + idx,
                                    fileMetadata.filePath(),
                                    fileMetadata.rootPath(),
                                    "Video (" + timeRange + "): " + fileName,
                                    idx,
                                    fileMetadata.fileSize(),
                                    fileMetadata.lastModifiedMillis(),
                                    fileMetadata.sha256Hash(),
                                    timeRange + " (Video)",
                                    ChunkModality.VIDEO,
                                    null,
                                    null,
                                    frames,
                                    progress
                            ));
                        }
                );
            } catch (IOException | RuntimeException e) {
                LOGGER.warn("Could not stream video keyframes from {}: {}", fileMetadata.filePath(), e.getMessage());
            }
        }

        // 2. Stream spoken audio track segments directly from ffmpeg pipe:1
        if (!isCancelled.getAsBoolean()) {
            try {
                AudioChunkingStrategy.streamAudioTrack(
                        fileMetadata, chunkIndexCounter, "Audio", durationSec, 0.5, 0.5, isCancelled, chunkConsumer);
            } catch (IOException | RuntimeException e) {
                LOGGER.debug("No decodable audio track in {}: {}", fileMetadata.filePath(), e.getMessage());
            }
        }
    }
}
