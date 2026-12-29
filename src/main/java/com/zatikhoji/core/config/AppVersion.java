package com.zatikhoji.core.config;

/**
 * Central application version and repository metadata.
 */
public final class AppVersion {

    public static final String CURRENT = "0.1.1";
    public static final String GITHUB_OWNER = "waqas-badar";
    public static final String GITHUB_REPO = "zati-khoji";
    public static final String RELEASES_PAGE_URL =
            "https://github.com/" + GITHUB_OWNER + "/" + GITHUB_REPO + "/releases";
    public static final String LATEST_RELEASE_API_URL =
            "https://api.github.com/repos/" + GITHUB_OWNER + "/" + GITHUB_REPO + "/releases/latest";

    private AppVersion() {
    }
}
