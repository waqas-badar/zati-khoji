package com.zatikhoji.util;

import java.io.BufferedInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.HexFormat;
import java.util.Objects;

/**
 * Streaming file hashing utility that avoids loading entire files into memory.
 */
public final class FileHashUtil {

    private static final int BUFFER_SIZE = 64 * 1024; // 64 KB

    private FileHashUtil() {
    }

    /**
     * Computes the lowercase hexadecimal SHA-256 digest of the given file using buffered streaming.
     *
     * @param file path to the file to hash
     * @return 64-character lowercase hex SHA-256 hash
     * @throws IOException if the file cannot be read
     */
    public static String sha256(Path file) throws IOException {
        Objects.requireNonNull(file, "file must not be null");

        MessageDigest digest = createSha256Digest();
        byte[] buffer = new byte[BUFFER_SIZE];

        try (InputStream in = new BufferedInputStream(Files.newInputStream(file), BUFFER_SIZE)) {
            int bytesRead;
            while ((bytesRead = in.read(buffer)) != -1) {
                digest.update(buffer, 0, bytesRead);
            }
        }

        return HexFormat.of().formatHex(digest.digest());
    }

    private static MessageDigest createSha256Digest() {
        try {
            return MessageDigest.getInstance("SHA-256");
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException("SHA-256 algorithm not available in JVM", e);
        }
    }
}
