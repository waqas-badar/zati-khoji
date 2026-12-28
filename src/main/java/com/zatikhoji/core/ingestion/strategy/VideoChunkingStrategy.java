package com.zatikhoji.core.ingestion.strategy;

import com.zatikhoji.core.config.IngestionConfig;
import com.zatikhoji.core.ingestion.ChunkModality;
import com.zatikhoji.core.ingestion.DocumentChunk;
import com.zatikhoji.core.ingestion.FileMetadata;
import com.zatikhoji.util.MediaDecoder;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Multimodal video chunking strategy for {@code .mp4}, {@code .mkv}, {@code .mov},
 * {@code .webm}, and {@code .avi}.
 * Indexes <b>both</b> sampled visual keyframes (30-second clips) and the spoken audio track
 * (30-second segments) so users can search by what is shown OR what is spoken.
 */
public class VideoChunkingStrategy implements ChunkingStrategy {

    private static final Logger LOGGER = LoggerFactory.getLogger(VideoChunkingStrategy.class);

    private static final Set<String> SUPPORTED = Set.of(".mp4", ".mkv", ".mov", ".webm", ".avi");
    private static final double KEYFRAME_INTERVAL_SECONDS = 5.0;
    private static final int FRAMES_PER_CLIP = 6; // 6 frames * 5s = 30-second visual clip
    private static final int MAX_KEYFRAMES_PER_VIDEO = 120; // up to 10 minutes at 1 frame / 5s

    @Override
    public boolean supports(String lowercaseExtension) {
        return SUPPORTED.contains(lowercaseExtension);
    }

    @Override
    public List<DocumentChunk> extractAndChunk(FileMetadata fileMetadata, IngestionConfig config) throws IOException {
        Path normalized = fileMetadata.filePath().toAbsolutePath().normalize();
        String fileName = normalized.getFileName() != null
                ? normalized.getFileName().toString().replace('_', ' ').replace('-', ' ')
                : normalized.toString();

        List<DocumentChunk> chunks = new ArrayList<>();
        AtomicInteger chunkIndexCounter = new AtomicInteger(0);

        // 1. Visual keyframe clips
        try {
            List<MediaDecoder.VideoFrame> frames = MediaDecoder.extractVideoKeyframes(
                    fileMetadata.filePath(), KEYFRAME_INTERVAL_SECONDS, MAX_KEYFRAMES_PER_VIDEO);

            for (int i = 0; i < frames.size(); i += FRAMES_PER_CLIP) {
                int endIdx = Math.min(i + FRAMES_PER_CLIP, frames.size());
                List<MediaDecoder.VideoFrame> slice = frames.subList(i, endIdx);

                int startSec = (int) Math.floor(slice.get(0).timestampSeconds());
                int endSec = (int) Math.ceil(slice.get(slice.size() - 1).timestampSeconds() + KEYFRAME_INTERVAL_SECONDS);
                String timeRange = AudioChunkingStrategy.formatTimestamp(startSec)
                        + " \u2013 " + AudioChunkingStrategy.formatTimestamp(endSec);

                List<BufferedImage> images = slice.stream().map(MediaDecoder.VideoFrame::image).toList();
                int idx = chunkIndexCounter.getAndIncrement();
                chunks.add(new DocumentChunk(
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
                        images
                ));
            }
        } catch (IOException | RuntimeException e) {
            LOGGER.warn("Could not extract video keyframes from {}: {}", fileMetadata.filePath(), e.getMessage());
        }

        // 2. Spoken audio track segments
        try {
            float[] pcm16k = MediaDecoder.decodeAudioToPcm16k(fileMetadata.filePath());
            AudioChunkingStrategy.appendAudioSegments(chunks, chunkIndexCounter, fileMetadata, pcm16k, "Audio");
        } catch (IOException | RuntimeException e) {
            LOGGER.debug("No decodable audio track in {}: {}", fileMetadata.filePath(), e.getMessage());
        }

        return List.copyOf(chunks);
    }
}
