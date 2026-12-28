package com.zatikhoji.core.embedding;

import ai.djl.huggingface.tokenizers.Encoding;
import ai.djl.huggingface.tokenizers.HuggingFaceTokenizer;
import ai.onnxruntime.NodeInfo;
import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OnnxValue;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import ai.onnxruntime.TensorInfo;

import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.FloatBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;
import java.util.function.Consumer;

/**
 * Local, offline {@link EmbeddingService} backed by Google's Apache 2.0 <b>EmbeddingGemma 2</b>
 * modular ONNX encoders (Text+Code and Vision) with Matryoshka 512-dim truncation,
 * L2 normalization, asymmetric retrieval prompts, and automatic idle memory offloading
 * (5 min for Text, 60s for Vision).
 */
public class EmbeddingGemma2Service implements EmbeddingService {

    public static final String MODEL_ID = "embeddinggemma-2-512d";
    public static final int DEFAULT_DIMENSIONS = 512;
    public static final int DEFAULT_MAX_SEQUENCE_LENGTH = 1024;

    // Gemma 4 / EmbeddingGemma 2 special token IDs from config.json
    private static final long BOS_TOKEN_ID = 2L;
    private static final long EOS_TOKEN_ID = 1L;
    private static final long BOI_TOKEN_ID = 255999L;
    private static final long IMAGE_TOKEN_ID = 258880L;
    private static final long EOI_TOKEN_ID = 258882L;
    private static final long BOA_TOKEN_ID = 256000L;
    private static final long AUDIO_TOKEN_ID = 258881L;
    private static final long EOA_TOKEN_ID = 258883L;
    private static final long VIDEO_TOKEN_ID = 258884L;
    private static final int BACKBONE_FEATURE_DIM = 512;

    public static final Duration TEXT_IDLE_TIMEOUT = Duration.ofMinutes(5);
    public static final Duration VISION_IDLE_TIMEOUT = Duration.ofSeconds(60);
    public static final Duration AUDIO_IDLE_TIMEOUT = Duration.ofSeconds(60);

    public static final String TOKENIZER_FILE_NAME = "tokenizer.json";
    public static final List<String> CANDIDATE_TEXT_MODEL_FILES = List.of(
            "model_q4.onnx",
            "model_q8.onnx",
            "model_quantized.onnx",
            "model.onnx"
    );
    public static final List<String> CANDIDATE_VISION_MODEL_FILES = List.of(
            "vision_encoder_q4.onnx",
            "vision_encoder_q8.onnx",
            "vision_encoder_quantized.onnx",
            "vision_encoder.onnx"
    );
    public static final List<String> CANDIDATE_AUDIO_MODEL_FILES = List.of(
            "audio_encoder_q4.onnx",
            "audio_encoder_q8.onnx",
            "audio_encoder_quantized.onnx",
            "audio_encoder.onnx"
    );

    private final Path modelDir;
    private final int dimensions;
    private final int maxSequenceLength;
    private final ManagedOnnxSession<TextEncoderHandle> textSession;
    private final ManagedOnnxSession<VisionEncoderHandle> visionSession;
    private final ManagedOnnxSession<AudioEncoderHandle> audioSession;

    public EmbeddingGemma2Service(Path modelDir) {
        this(modelDir, DEFAULT_DIMENSIONS, DEFAULT_MAX_SEQUENCE_LENGTH, TEXT_IDLE_TIMEOUT, VISION_IDLE_TIMEOUT, null);
    }

    public EmbeddingGemma2Service(Path modelDir, Consumer<String> statusCallback) {
        this(modelDir, DEFAULT_DIMENSIONS, DEFAULT_MAX_SEQUENCE_LENGTH, TEXT_IDLE_TIMEOUT, VISION_IDLE_TIMEOUT, statusCallback);
    }

    public EmbeddingGemma2Service(
            Path modelDir,
            int dimensions,
            int maxSequenceLength,
            Duration textIdleTimeout,
            Consumer<String> statusCallback
    ) {
        this(modelDir, dimensions, maxSequenceLength, textIdleTimeout, VISION_IDLE_TIMEOUT, statusCallback);
    }

    public EmbeddingGemma2Service(
            Path modelDir,
            int dimensions,
            int maxSequenceLength,
            Duration textIdleTimeout,
            Duration visionIdleTimeout,
            Consumer<String> statusCallback
    ) {
        this.modelDir = Objects.requireNonNull(modelDir, "modelDir must not be null")
                .toAbsolutePath()
                .normalize();
        if (dimensions <= 0 || dimensions > 768) {
            throw new IllegalArgumentException("dimensions must be between 1 and 768");
        }
        if (maxSequenceLength <= 0) {
            throw new IllegalArgumentException("maxSequenceLength must be positive");
        }
        this.dimensions = dimensions;
        this.maxSequenceLength = maxSequenceLength;

        Runnable onTextWake = statusCallback != null
                ? () -> statusCallback.accept("Waking up EmbeddingGemma 2 text encoder...")
                : null;
        Runnable onVisionWake = statusCallback != null
                ? () -> statusCallback.accept("Loading EmbeddingGemma 2 vision encoder...")
                : null;
        Runnable onAudioWake = statusCallback != null
                ? () -> statusCallback.accept("Loading EmbeddingGemma 2 audio encoder...")
                : null;

        this.textSession = new ManagedOnnxSession<>(
                "embeddinggemma2-text",
                this::loadTextEncoder,
                textIdleTimeout,
                onTextWake
        );
        this.visionSession = new ManagedOnnxSession<>(
                "embeddinggemma2-vision",
                this::loadVisionEncoder,
                visionIdleTimeout,
                onVisionWake
        );
        this.audioSession = new ManagedOnnxSession<>(
                "embeddinggemma2-audio",
                this::loadAudioEncoder,
                AUDIO_IDLE_TIMEOUT,
                onAudioWake
        );
    }

    /**
     * Checks whether both a supported ONNX text model file and {@code tokenizer.json} exist in {@code modelDir}.
     */
    public static boolean isModelAvailable(Path modelDir) {
        if (modelDir == null || !Files.isDirectory(modelDir)) {
            return false;
        }
        return resolveTextModelPath(modelDir).isPresent()
                && Files.isRegularFile(modelDir.resolve(TOKENIZER_FILE_NAME));
    }

    /**
     * Checks whether a supported ONNX vision encoder file exists in {@code modelDir}.
     */
    public static boolean isVisionModelAvailable(Path modelDir) {
        return resolveVisionModelPath(modelDir).isPresent();
    }

    public static boolean isAudioModelAvailable(Path modelDir) {
        return resolveAudioModelPath(modelDir).isPresent();
    }

    public static Optional<Path> resolveTextModelPath(Path modelDir) {
        return resolveFirstPresent(modelDir, CANDIDATE_TEXT_MODEL_FILES);
    }

    public static Optional<Path> resolveVisionModelPath(Path modelDir) {
        return resolveFirstPresent(modelDir, CANDIDATE_VISION_MODEL_FILES);
    }

    public static Optional<Path> resolveAudioModelPath(Path modelDir) {
        return resolveFirstPresent(modelDir, CANDIDATE_AUDIO_MODEL_FILES);
    }

    private static Optional<Path> resolveFirstPresent(Path modelDir, List<String> candidates) {
        if (modelDir == null || !Files.isDirectory(modelDir)) {
            return Optional.empty();
        }
        for (String candidate : candidates) {
            Path p = modelDir.resolve(candidate);
            if (Files.isRegularFile(p)) {
                return Optional.of(p);
            }
        }
        return Optional.empty();
    }

    public static String formatQuery(String query) {
        if (query == null || query.isBlank()) {
            throw new IllegalArgumentException("query must not be null or blank");
        }
        return "task: search result | query: " + query.trim();
    }

    public static String formatDocument(String title, String content) {
        if (content == null || content.isBlank()) {
            throw new IllegalArgumentException("content must not be null or blank");
        }
        String safeTitle = (title == null || title.isBlank()) ? "none" : title.trim();
        return "title: " + safeTitle + " | text: " + content.trim();
    }

    @Override
    public String modelId() {
        return MODEL_ID;
    }

    @Override
    public int dimensions() {
        return dimensions;
    }

    @Override
    public float[] embed(String text) {
        return embedDocument(null, text);
    }

    @Override
    public float[] embedQuery(String query) {
        return embedFormatted(formatQuery(query));
    }

    @Override
    public float[] embedDocument(String title, String content) {
        return embedFormatted(formatDocument(title, content));
    }

    @Override
    public boolean supportsVision() {
        return isVisionModelAvailable(modelDir);
    }

    @Override
    public float[] embedImage(BufferedImage image) {
        Objects.requireNonNull(image, "image must not be null");
        try {
            float[][] imageFeatures = visionSession.execute(handle -> runVisionEncoder(handle, image));
            return textSession.execute(handle -> runMultimodalImageEmbedding(handle, imageFeatures));
        } catch (RuntimeException e) {
            throw e;
        } catch (Exception e) {
            throw new IllegalStateException("EmbeddingGemma 2 vision inference failed: " + e.getMessage(), e);
        }
    }

    @Override
    public boolean supportsAudio() {
        return isAudioModelAvailable(modelDir);
    }

    @Override
    public float[] embedAudio(float[] pcm16k) {
        Objects.requireNonNull(pcm16k, "pcm16k must not be null");
        try {
            float[][] audioFeatures = audioSession.execute(handle -> runAudioEncoder(handle, pcm16k));
            return textSession.execute(handle -> runMultimodalAudioEmbedding(handle, audioFeatures));
        } catch (RuntimeException e) {
            throw e;
        } catch (Exception e) {
            throw new IllegalStateException("EmbeddingGemma 2 audio inference failed: " + e.getMessage(), e);
        }
    }

    @Override
    public float[] embedVideo(List<BufferedImage> frames) {
        Objects.requireNonNull(frames, "frames must not be null");
        if (frames.isEmpty()) {
            throw new IllegalArgumentException("frames must not be empty");
        }
        try {
            List<float[][]> perFrameFeatures = visionSession.execute(handle -> {
                List<float[][]> collected = new java.util.ArrayList<>(frames.size());
                for (BufferedImage frame : frames) {
                    collected.add(runVisionEncoder(handle, frame));
                }
                return collected;
            });
            return textSession.execute(handle -> runMultimodalVideoEmbedding(handle, perFrameFeatures));
        } catch (RuntimeException e) {
            throw e;
        } catch (Exception e) {
            throw new IllegalStateException("EmbeddingGemma 2 video inference failed: " + e.getMessage(), e);
        }
    }

    public boolean isTextEncoderLoaded() {
        return textSession.isLoaded();
    }

    public boolean isVisionEncoderLoaded() {
        return visionSession.isLoaded();
    }

    public boolean isAudioEncoderLoaded() {
        return audioSession.isLoaded();
    }

    public void unloadIfIdle() {
        textSession.unloadIfIdle();
        visionSession.unloadIfIdle();
        audioSession.unloadIfIdle();
    }

    @Override
    public float minSemanticCosine() {
        // Calibrated for EmbeddingGemma 2 (512d MRL): noise sits ~0.55-0.64, true matches >= 0.68
        return 0.66f;
    }

    @Override
    public float maxSemanticCosineDrop() {
        // Keeps tightly relevant multi-page matches while dropping unrelated cross-file noise
        return 0.08f;
    }

    @Override
    public void close() {
        textSession.close();
        visionSession.close();
        audioSession.close();
    }

    private float[] embedFormatted(String formattedText) {
        try {
            return textSession.execute(handle -> runTextInference(handle, formattedText));
        } catch (RuntimeException e) {
            throw e;
        } catch (Exception e) {
            throw new IllegalStateException("EmbeddingGemma 2 inference failed: " + e.getMessage(), e);
        }
    }

    private TextEncoderHandle loadTextEncoder() throws IOException, OrtException {
        Path modelPath = resolveTextModelPath(modelDir)
                .orElseThrow(() -> new IOException(
                        "EmbeddingGemma 2 ONNX text model not found in " + modelDir
                                + ". Expected one of " + CANDIDATE_TEXT_MODEL_FILES));
        Path tokenizerPath = modelDir.resolve(TOKENIZER_FILE_NAME);
        if (!Files.isRegularFile(tokenizerPath)) {
            throw new IOException("Tokenizer file not found: " + tokenizerPath);
        }

        OrtEnvironment env = OrtEnvironment.getEnvironment();
        OrtSession.SessionOptions options = new OrtSession.SessionOptions();
        options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);

        OrtSession session = env.createSession(modelPath.toString(), options);
        HuggingFaceTokenizer tokenizer = HuggingFaceTokenizer.newInstance(
                tokenizerPath,
                Map.of(
                        "maxLength", String.valueOf(maxSequenceLength),
                        "truncation", "true"
                )
        );
        return new TextEncoderHandle(env, session, tokenizer);
    }

    private VisionEncoderHandle loadVisionEncoder() throws IOException, OrtException {
        Path modelPath = resolveVisionModelPath(modelDir)
                .orElseThrow(() -> new IOException(
                        "EmbeddingGemma 2 ONNX vision model not found in " + modelDir
                                + ". Expected one of " + CANDIDATE_VISION_MODEL_FILES));

        OrtEnvironment env = OrtEnvironment.getEnvironment();
        OrtSession.SessionOptions options = new OrtSession.SessionOptions();
        options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);

        OrtSession session = env.createSession(modelPath.toString(), options);
        String inputName = resolveVisionInputName(session);
        int[] hw = resolveVisionResolution(session, inputName);
        return new VisionEncoderHandle(env, session, inputName, hw[0], hw[1]);
    }

    private AudioEncoderHandle loadAudioEncoder() throws IOException, OrtException {
        Path modelPath = resolveAudioModelPath(modelDir)
                .orElseThrow(() -> new IOException(
                        "EmbeddingGemma 2 ONNX audio model not found in " + modelDir
                                + ". Expected one of " + CANDIDATE_AUDIO_MODEL_FILES));

        OrtEnvironment env = OrtEnvironment.getEnvironment();
        OrtSession.SessionOptions options = new OrtSession.SessionOptions();
        options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);

        OrtSession session = env.createSession(modelPath.toString(), options);
        return new AudioEncoderHandle(env, session);
    }

    private float[] runTextInference(TextEncoderHandle handle, String formattedText) throws OrtException {
        Encoding encoding = handle.tokenizer.encode(formattedText);
        long[] ids = encoding.getIds();
        long[] attentionMask = encoding.getAttentionMask();

        return runBackbone(handle, ids, attentionMask, null, null, null);
    }

    private float[] runMultimodalImageEmbedding(TextEncoderHandle handle, float[][] imageFeatures)
            throws OrtException {
        if (!handle.session.getInputNames().contains("image_features")) {
            throw new IllegalStateException(
                    "Active text backbone does not accept 'image_features'. "
                            + "Use the unified multimodal model_q4.onnx from onnx-community/embeddinggemma-2-ONNX.");
        }

        int numImageTokens = imageFeatures.length;
        long[] ids = new long[numImageTokens + 4];
        ids[0] = BOS_TOKEN_ID;
        ids[1] = BOI_TOKEN_ID;
        Arrays.fill(ids, 2, 2 + numImageTokens, IMAGE_TOKEN_ID);
        ids[2 + numImageTokens] = EOI_TOKEN_ID;
        ids[3 + numImageTokens] = EOS_TOKEN_ID;

        long[] attentionMask = new long[ids.length];
        Arrays.fill(attentionMask, 1L);

        return runBackbone(handle, ids, attentionMask, imageFeatures, null, null);
    }

    private float[] runMultimodalVideoEmbedding(TextEncoderHandle handle, List<float[][]> perFrameFeatures)
            throws OrtException {
        if (!handle.session.getInputNames().contains("video_features")) {
            throw new IllegalStateException(
                    "Active text backbone does not accept 'video_features'. "
                            + "Use the unified multimodal model_q4.onnx from onnx-community/embeddinggemma-2-ONNX.");
        }

        int totalVideoTokens = 0;
        for (float[][] frameFeat : perFrameFeatures) {
            totalVideoTokens += frameFeat.length;
        }
        float[][] concatenated = new float[totalVideoTokens][];
        int copyPos = 0;
        for (float[][] frameFeat : perFrameFeatures) {
            System.arraycopy(frameFeat, 0, concatenated, copyPos, frameFeat.length);
            copyPos += frameFeat.length;
        }

        // [BOS, (BOI, VIDEO_TOKEN * n, EOI)..., EOS]
        int totalSeqLen = 2 + totalVideoTokens + (perFrameFeatures.size() * 2);
        long[] ids = new long[totalSeqLen];
        int pos = 0;
        ids[pos++] = BOS_TOKEN_ID;
        for (float[][] frameFeat : perFrameFeatures) {
            ids[pos++] = BOI_TOKEN_ID;
            Arrays.fill(ids, pos, pos + frameFeat.length, VIDEO_TOKEN_ID);
            pos += frameFeat.length;
            ids[pos++] = EOI_TOKEN_ID;
        }
        ids[pos] = EOS_TOKEN_ID;

        long[] attentionMask = new long[ids.length];
        Arrays.fill(attentionMask, 1L);

        return runBackbone(handle, ids, attentionMask, null, concatenated, null);
    }

    private float[] runMultimodalAudioEmbedding(TextEncoderHandle handle, float[][] audioFeatures)
            throws OrtException {
        if (!handle.session.getInputNames().contains("audio_features")) {
            throw new IllegalStateException(
                    "Active text backbone does not accept 'audio_features'. "
                            + "Use the unified multimodal model_q4.onnx from onnx-community/embeddinggemma-2-ONNX.");
        }

        int numAudioTokens = audioFeatures.length;
        long[] ids = new long[numAudioTokens + 4];
        ids[0] = BOS_TOKEN_ID;
        ids[1] = BOA_TOKEN_ID;
        Arrays.fill(ids, 2, 2 + numAudioTokens, AUDIO_TOKEN_ID);
        ids[2 + numAudioTokens] = EOA_TOKEN_ID;
        ids[3 + numAudioTokens] = EOS_TOKEN_ID;

        long[] attentionMask = new long[ids.length];
        Arrays.fill(attentionMask, 1L);

        return runBackbone(handle, ids, attentionMask, null, null, audioFeatures);
    }

    private float[] runBackbone(
            TextEncoderHandle handle,
            long[] ids,
            long[] attentionMask,
            float[][] imageFeatures,
            float[][] videoFeatures,
            float[][] audioFeatures
    ) throws OrtException {
        long[][] inputIdsBatch = new long[][]{ids};
        long[][] attentionMaskBatch = new long[][]{attentionMask};
        Set<String> expectedInputs = handle.session.getInputNames();

        List<OnnxTensor> toClose = new java.util.ArrayList<>();
        try {
            Map<String, OnnxTensor> inputs = new HashMap<>();

            OnnxTensor idsTensor = OnnxTensor.createTensor(handle.env, inputIdsBatch);
            toClose.add(idsTensor);
            inputs.put("input_ids", idsTensor);

            if (expectedInputs.contains("attention_mask")) {
                OnnxTensor maskTensor = OnnxTensor.createTensor(handle.env, attentionMaskBatch);
                toClose.add(maskTensor);
                inputs.put("attention_mask", maskTensor);
            }

            if (expectedInputs.contains("image_features")) {
                OnnxTensor imgTensor = imageFeatures != null
                        ? OnnxTensor.createTensor(handle.env, imageFeatures)
                        : createEmptyFeaturesTensor(handle.env);
                toClose.add(imgTensor);
                inputs.put("image_features", imgTensor);
            }
            if (expectedInputs.contains("video_features")) {
                OnnxTensor vidTensor = videoFeatures != null
                        ? OnnxTensor.createTensor(handle.env, videoFeatures)
                        : createEmptyFeaturesTensor(handle.env);
                toClose.add(vidTensor);
                inputs.put("video_features", vidTensor);
            }
            if (expectedInputs.contains("audio_features")) {
                OnnxTensor audTensor = audioFeatures != null
                        ? OnnxTensor.createTensor(handle.env, audioFeatures)
                        : createEmptyFeaturesTensor(handle.env);
                toClose.add(audTensor);
                inputs.put("audio_features", audTensor);
            }

            try (OrtSession.Result result = handle.session.run(inputs)) {
                OnnxValue outputValue = selectOutput(result);
                Object raw = outputValue.getValue();

                if (raw instanceof float[][] pooled) {
                    return truncateAndNormalize(pooled[0], dimensions);
                }
                if (raw instanceof float[][][] hiddenStates) {
                    return poolTruncateAndNormalize(hiddenStates[0], attentionMask, dimensions);
                }
                throw new IllegalStateException("Unsupported ONNX output tensor type: "
                        + (raw == null ? "null" : raw.getClass().getName()));
            }
        } finally {
            for (OnnxTensor t : toClose) {
                t.close();
            }
        }
    }

    private static OnnxTensor createEmptyFeaturesTensor(OrtEnvironment env) throws OrtException {
        return OnnxTensor.createTensor(env, FloatBuffer.allocate(0), new long[]{0, BACKBONE_FEATURE_DIM});
    }

    private float[][] runVisionEncoder(VisionEncoderHandle handle, BufferedImage image) throws OrtException {
        ImagePreprocessor.PatchifiedImage patchified = ImagePreprocessor.toPatchTensors(
                image, handle.height, handle.width);

        try (OnnxTensor pixelTensor = OnnxTensor.createTensor(handle.env, patchified.pixelValues());
             OnnxTensor posTensor = OnnxTensor.createTensor(handle.env, patchified.pixelPositionIds())) {

            Map<String, OnnxTensor> inputs = new HashMap<>();
            inputs.put(handle.inputName, pixelTensor);
            if (handle.session.getInputNames().contains("pixel_position_ids")) {
                inputs.put("pixel_position_ids", posTensor);
            }

            try (OrtSession.Result result = handle.session.run(inputs)) {
                OnnxValue outputValue = result.get("image_features").orElseGet(() -> result.get(0));
                Object raw = outputValue.getValue();

                if (raw instanceof float[][] features2d) {
                    return features2d;
                }
                if (raw instanceof float[][][] features3d) {
                    return features3d[0];
                }
                throw new IllegalStateException("Unsupported Vision ONNX output tensor type: "
                        + (raw == null ? "null" : raw.getClass().getName()));
            }
        }
    }

    private float[][] runAudioEncoder(AudioEncoderHandle handle, float[] pcm16k) throws OrtException {
        AudioPreprocessor.MelFeatures mel = AudioPreprocessor.toLogMelFeatures(pcm16k);

        try (OnnxTensor featTensor = OnnxTensor.createTensor(handle.env, mel.inputFeatures());
             OnnxTensor maskTensor = OnnxTensor.createTensor(handle.env, mel.inputFeaturesMask())) {

            Map<String, OnnxTensor> inputs = new HashMap<>();
            inputs.put("input_features", featTensor);
            if (handle.session.getInputNames().contains("input_features_mask")) {
                inputs.put("input_features_mask", maskTensor);
            }

            try (OrtSession.Result result = handle.session.run(inputs)) {
                OnnxValue outputValue = result.get("audio_features").orElseGet(() -> result.get(0));
                Object raw = outputValue.getValue();

                if (raw instanceof float[][] features2d) {
                    return features2d;
                }
                if (raw instanceof float[][][] features3d) {
                    return features3d[0];
                }
                throw new IllegalStateException("Unsupported Audio ONNX output tensor type: "
                        + (raw == null ? "null" : raw.getClass().getName()));
            }
        }
    }

    private static String resolveVisionInputName(OrtSession session) {
        if (session.getInputNames().contains("pixel_values")) {
            return "pixel_values";
        }
        return session.getInputNames().iterator().next();
    }

    private static int[] resolveVisionResolution(OrtSession session, String inputName) throws OrtException {
        NodeInfo info = session.getInputInfo().get(inputName);
        if (info != null && info.getInfo() instanceof TensorInfo tensorInfo) {
            long[] shape = tensorInfo.getShape();
            if (shape != null && shape.length == 4) {
                int h = shape[2] > 0 ? (int) shape[2] : ImagePreprocessor.DEFAULT_VISION_SIZE;
                int w = shape[3] > 0 ? (int) shape[3] : ImagePreprocessor.DEFAULT_VISION_SIZE;
                return new int[]{h, w};
            }
        }
        return new int[]{ImagePreprocessor.DEFAULT_VISION_SIZE, ImagePreprocessor.DEFAULT_VISION_SIZE};
    }

    private static OnnxValue selectOutput(OrtSession.Result result) {
        Optional<OnnxValue> imageEmbeds = result.get("image_embeds");
        if (imageEmbeds.isPresent()) {
            return imageEmbeds.get();
        }
        Optional<OnnxValue> sentenceEmbedding = result.get("sentence_embedding");
        if (sentenceEmbedding.isPresent()) {
            return sentenceEmbedding.get();
        }
        Optional<OnnxValue> lastHidden = result.get("last_hidden_state");
        if (lastHidden.isPresent()) {
            return lastHidden.get();
        }
        return result.get(0);
    }

    /**
     * Mask-aware mean pooling followed by Matryoshka truncation and L2 normalization.
     */
    static float[] poolTruncateAndNormalize(float[][] tokenEmbeddings, long[] attentionMask, int targetDimensions) {
        if (tokenEmbeddings == null || tokenEmbeddings.length == 0) {
            throw new IllegalArgumentException("tokenEmbeddings must not be empty");
        }
        int seqLen = Math.min(tokenEmbeddings.length, attentionMask.length);
        int hiddenDim = tokenEmbeddings[0].length;
        int outDim = Math.min(targetDimensions, hiddenDim);

        float[] pooled = new float[outDim];
        float maskSum = 0.0f;

        for (int t = 0; t < seqLen; t++) {
            float weight = attentionMask[t] != 0L ? 1.0f : 0.0f;
            if (weight == 0.0f) {
                continue;
            }
            maskSum += weight;
            float[] tokenVec = tokenEmbeddings[t];
            for (int d = 0; d < outDim; d++) {
                pooled[d] += tokenVec[d];
            }
        }

        float denom = Math.max(maskSum, 1e-9f);
        for (int d = 0; d < outDim; d++) {
            pooled[d] /= denom;
        }
        return l2Normalize(pooled);
    }

    static float[] truncateAndNormalize(float[] vector, int targetDimensions) {
        int outDim = Math.min(targetDimensions, vector.length);
        float[] truncated = new float[outDim];
        System.arraycopy(vector, 0, truncated, 0, outDim);
        return l2Normalize(truncated);
    }

    static float[] l2Normalize(float[] vector) {
        double sumSquares = 0.0;
        for (float v : vector) {
            sumSquares += (double) v * (double) v;
        }
        float norm = (float) Math.sqrt(sumSquares);
        if (norm < 1e-12f) {
            return vector;
        }
        float[] normalized = new float[vector.length];
        for (int i = 0; i < vector.length; i++) {
            normalized[i] = vector[i] / norm;
        }
        return normalized;
    }

    private record TextEncoderHandle(
            OrtEnvironment env,
            OrtSession session,
            HuggingFaceTokenizer tokenizer
    ) implements AutoCloseable {
        @Override
        public void close() throws Exception {
            Exception firstError = null;
            try {
                tokenizer.close();
            } catch (Exception e) {
                firstError = e;
            }
            try {
                session.close();
            } catch (Exception e) {
                if (firstError == null) {
                    firstError = e;
                } else {
                    firstError.addSuppressed(e);
                }
            }
            if (firstError != null) {
                throw firstError;
            }
        }
    }

    private record VisionEncoderHandle(
            OrtEnvironment env,
            OrtSession session,
            String inputName,
            int height,
            int width
    ) implements AutoCloseable {
        @Override
        public void close() throws Exception {
            session.close();
        }
    }

    private record AudioEncoderHandle(
            OrtEnvironment env,
            OrtSession session
    ) implements AutoCloseable {
        @Override
        public void close() throws Exception {
            session.close();
        }
    }
}
