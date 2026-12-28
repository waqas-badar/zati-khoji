package com.zatikhoji.core.config;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.file.Path;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class AppStateStoreTest {

    @Test
    void loadsEmptyWhenNoStateFileExists(@TempDir Path tempDir) throws IOException {
        AppStateStore store = new AppStateStore(tempDir.resolve(".zati-khoji"));

        assertTrue(store.loadWatchedRoots().isEmpty());
        assertEquals(
                tempDir.resolve(".zati-khoji").resolve("indexes").resolve(AppStateStore.DEFAULT_MODEL_ID)
                        .toAbsolutePath().normalize(),
                store.getIndexDir()
        );
    }

    @Test
    void savesLoadsDeduplicatesAndRemovesWatchedRoots(@TempDir Path tempDir) throws IOException {
        Path stateDir = tempDir.resolve(".zati-khoji");
        AppStateStore store = new AppStateStore(stateDir);

        Path dirA = tempDir.resolve("docs").toAbsolutePath().normalize();
        Path dirADuplicate = tempDir.resolve("docs").resolve("nested").resolve("..");
        Path dirB = tempDir.resolve("notes").toAbsolutePath().normalize();

        store.saveWatchedRoots(List.of(dirA, dirADuplicate, dirB, dirA));

        // Verify persistence across a fresh store instance
        AppStateStore reloadedStore = new AppStateStore(stateDir);
        assertEquals(List.of(dirA, dirB), reloadedStore.loadWatchedRoots());

        // Add duplicate and new root
        Path dirC = tempDir.resolve("projects").toAbsolutePath().normalize();
        assertEquals(List.of(dirA, dirB), reloadedStore.addWatchedRoot(dirADuplicate));
        assertEquals(List.of(dirA, dirB, dirC), reloadedStore.addWatchedRoot(dirC));

        // Remove root B
        assertEquals(List.of(dirA, dirC), reloadedStore.removeWatchedRoot(dirB));
        assertEquals(List.of(dirA, dirC), new AppStateStore(stateDir).loadWatchedRoots());
    }
}
