import { defineConfig } from "vitest/config";

export default defineConfig({
  test: {
    exclude: ["node_modules/**", "dist/**", "desktop/**"],
    testTimeout: 15000,
  },
});
