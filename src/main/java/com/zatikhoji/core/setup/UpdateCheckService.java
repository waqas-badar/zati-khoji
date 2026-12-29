package com.zatikhoji.core.setup;

import com.zatikhoji.core.config.AppVersion;

import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.time.Duration;
import java.util.Objects;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Privacy-friendly GitHub Releases update checker (Option A: notifier only).
 * Never runs automatically unless the user explicitly opts in or clicks "Check for Updates".
 */
public class UpdateCheckService {

    public enum Status {
        UP_TO_DATE,
        UPDATE_AVAILABLE,
        ERROR
    }

    public record UpdateCheckResult(
            Status status,
            String currentVersion,
            String latestVersion,
            String releaseName,
            String releaseUrl,
            String releaseNotes,
            String message
    ) {
    }

    private final HttpClient httpClient;

    public UpdateCheckService() {
        this.httpClient = HttpClient.newBuilder()
                .followRedirects(HttpClient.Redirect.NORMAL)
                .connectTimeout(Duration.ofSeconds(10))
                .build();
    }

    public UpdateCheckResult checkForUpdates() {
        return checkForUpdates(AppVersion.CURRENT, AppVersion.LATEST_RELEASE_API_URL);
    }

    UpdateCheckResult checkForUpdates(String currentVersion, String apiUrl) {
        Objects.requireNonNull(currentVersion, "currentVersion must not be null");
        Objects.requireNonNull(apiUrl, "apiUrl must not be null");

        try {
            HttpRequest request = HttpRequest.newBuilder()
                    .uri(URI.create(apiUrl))
                    .header("Accept", "application/vnd.github+json")
                    .header("User-Agent", "Zati-Khoji/" + currentVersion)
                    .timeout(Duration.ofSeconds(10))
                    .GET()
                    .build();

            HttpResponse<String> response = httpClient.send(request, HttpResponse.BodyHandlers.ofString());
            if (response.statusCode() == 404) {
                return new UpdateCheckResult(
                        Status.UP_TO_DATE, currentVersion, currentVersion, "",
                        AppVersion.RELEASES_PAGE_URL, "",
                        "No published releases found yet (current: v" + normalizeVersion(currentVersion) + ")."
                );
            }
            if (response.statusCode() != 200) {
                return new UpdateCheckResult(
                        Status.ERROR, currentVersion, "", "",
                        AppVersion.RELEASES_PAGE_URL, "",
                        "Update check failed (GitHub HTTP " + response.statusCode() + ")."
                );
            }

            return parseReleaseJson(currentVersion, response.body());
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            return new UpdateCheckResult(
                    Status.ERROR, currentVersion, "", "",
                    AppVersion.RELEASES_PAGE_URL, "",
                    "Update check cancelled."
            );
        } catch (IOException e) {
            return new UpdateCheckResult(
                    Status.ERROR, currentVersion, "", "",
                    AppVersion.RELEASES_PAGE_URL, "",
                    "Could not reach GitHub to check for updates: " + e.getMessage()
            );
        }
    }

    static UpdateCheckResult parseReleaseJson(String currentVersion, String json) {
        String tagName = extractJsonString(json, "tag_name");
        if (tagName == null || tagName.isBlank()) {
            return new UpdateCheckResult(
                    Status.ERROR, currentVersion, "", "",
                    AppVersion.RELEASES_PAGE_URL, "",
                    "Unexpected response from GitHub Releases API (missing tag_name)."
            );
        }

        String latestVersion = normalizeVersion(tagName);
        String htmlUrl = extractJsonString(json, "html_url");
        if (htmlUrl == null || htmlUrl.isBlank()) {
            htmlUrl = AppVersion.RELEASES_PAGE_URL;
        }
        String releaseName = extractJsonString(json, "name");
        if (releaseName == null || releaseName.isBlank()) {
            releaseName = "Zati-Khoji v" + latestVersion;
        }
        String body = extractJsonString(json, "body");
        String notes = summarizeReleaseNotes(body);

        if (compareVersions(latestVersion, currentVersion) > 0) {
            return new UpdateCheckResult(
                    Status.UPDATE_AVAILABLE,
                    normalizeVersion(currentVersion),
                    latestVersion,
                    releaseName,
                    htmlUrl,
                    notes,
                    "Update available: v" + latestVersion + " (you have v" + normalizeVersion(currentVersion) + ")."
            );
        }

        return new UpdateCheckResult(
                Status.UP_TO_DATE,
                normalizeVersion(currentVersion),
                latestVersion,
                releaseName,
                htmlUrl,
                notes,
                "You're up to date (v" + normalizeVersion(currentVersion) + ")."
        );
    }

    /**
     * Compares two semantic version strings (e.g. {@code "v0.1.1"} vs {@code "0.1.0"}).
     *
     * @return positive if {@code a > b}, negative if {@code a < b}, zero if equal.
     */
    public static int compareVersions(String a, String b) {
        int[] partsA = parseVersionParts(a);
        int[] partsB = parseVersionParts(b);
        int maxLen = Math.max(partsA.length, partsB.length);
        for (int i = 0; i < maxLen; i++) {
            int va = i < partsA.length ? partsA[i] : 0;
            int vb = i < partsB.length ? partsB[i] : 0;
            if (va != vb) {
                return Integer.compare(va, vb);
            }
        }
        return 0;
    }

    public static String normalizeVersion(String raw) {
        if (raw == null) {
            return "0.0.0";
        }
        String trimmed = raw.trim();
        if (trimmed.startsWith("v") || trimmed.startsWith("V")) {
            trimmed = trimmed.substring(1);
        }
        return trimmed;
    }

    private static int[] parseVersionParts(String version) {
        String clean = normalizeVersion(version);
        int dashIdx = clean.indexOf('-');
        if (dashIdx >= 0) {
            clean = clean.substring(0, dashIdx);
        }
        String[] tokens = clean.split("\\.");
        int[] nums = new int[tokens.length];
        for (int i = 0; i < tokens.length; i++) {
            try {
                nums[i] = Integer.parseInt(tokens[i].replaceAll("[^0-9]", ""));
            } catch (NumberFormatException e) {
                nums[i] = 0;
            }
        }
        return nums;
    }

    private static String extractJsonString(String json, String key) {
        if (json == null || key == null) {
            return null;
        }
        Pattern pattern = Pattern.compile("\"" + Pattern.quote(key) + "\"\\s*:\\s*\"((?:\\\\.|[^\"\\\\])*)\"");
        Matcher matcher = pattern.matcher(json);
        if (!matcher.find()) {
            return null;
        }
        return unescapeJson(matcher.group(1));
    }

    private static String unescapeJson(String raw) {
        StringBuilder sb = new StringBuilder(raw.length());
        for (int i = 0; i < raw.length(); i++) {
            char c = raw.charAt(i);
            if (c == '\\' && i + 1 < raw.length()) {
                char next = raw.charAt(++i);
                switch (next) {
                    case 'n' -> sb.append('\n');
                    case 'r' -> sb.append('\r');
                    case 't' -> sb.append('\t');
                    case '"' -> sb.append('"');
                    case '\\' -> sb.append('\\');
                    case '/' -> sb.append('/');
                    default -> sb.append(next);
                }
            } else {
                sb.append(c);
            }
        }
        return sb.toString();
    }

    private static String summarizeReleaseNotes(String body) {
        if (body == null || body.isBlank()) {
            return "";
        }
        String cleaned = body.replace("\r\n", "\n").trim();
        if (cleaned.length() > 300) {
            return cleaned.substring(0, 297).trim() + "...";
        }
        return cleaned;
    }
}
