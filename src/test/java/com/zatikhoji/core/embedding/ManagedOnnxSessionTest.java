package com.zatikhoji.core.embedding;

import org.junit.jupiter.api.Test;

import java.time.Duration;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class ManagedOnnxSessionTest {

    private static final class FakeSession implements AutoCloseable {
        final AtomicBoolean closed = new AtomicBoolean(false);

        @Override
        public void close() {
            closed.set(true);
        }
    }

    @Test
    void lazyLoadsOffloadsAfterIdleTimeoutAndReloadsOnNextUse() throws Exception {
        AtomicInteger loadCount = new AtomicInteger(0);
        AtomicInteger wakeCount = new AtomicInteger(0);

        try (ManagedOnnxSession<FakeSession> managed = new ManagedOnnxSession<>(
                "test-text",
                () -> {
                    loadCount.incrementAndGet();
                    return new FakeSession();
                },
                Duration.ofMillis(120),
                wakeCount::incrementAndGet
        )) {
            assertFalse(managed.isLoaded(), "Session should not be loaded before first use");

            boolean openDuringFirst = managed.execute(s -> !s.closed.get());
            assertTrue(openDuringFirst);
            assertEquals(1, loadCount.get());
            assertEquals(1, wakeCount.get());
            assertTrue(managed.isLoaded());

            // Wait past idle timeout
            Thread.sleep(280);
            assertFalse(managed.isLoaded(), "Session should offload automatically after idle timeout");

            // Next call transparently reloads
            boolean openDuringSecond = managed.execute(s -> !s.closed.get());
            assertTrue(openDuringSecond);
            assertEquals(2, loadCount.get());
            assertEquals(2, wakeCount.get());
        }
    }

    @Test
    void guardPreventsUnloadWhileInferenceIsInFlight() throws Exception {
        CountDownLatch enteredInference = new CountDownLatch(1);
        CountDownLatch releaseInference = new CountDownLatch(1);
        ExecutorService executor = Executors.newSingleThreadExecutor();

        try (ManagedOnnxSession<FakeSession> managed = new ManagedOnnxSession<>(
                "test-vision",
                FakeSession::new,
                Duration.ofMillis(80),
                null
        )) {
            Future<Boolean> inFlight = executor.submit(() -> managed.execute(session -> {
                enteredInference.countDown();
                releaseInference.await(3, TimeUnit.SECONDS);
                return !session.closed.get();
            }));

            assertTrue(enteredInference.await(2, TimeUnit.SECONDS));
            assertEquals(1, managed.activeInferences());

            // Attempt forced idle unload while inference is active
            managed.unloadIfIdle();
            assertTrue(managed.isLoaded(), "Guard must prevent unload while inference is active");

            releaseInference.countDown();
            assertTrue(inFlight.get(2, TimeUnit.SECONDS), "Session must remain open until inference finishes");

            // After completion + idle timeout, it offloads cleanly
            Thread.sleep(200);
            assertFalse(managed.isLoaded());
        } finally {
            executor.shutdownNow();
        }
    }
}
