import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Test-Time Compute Playground",
  description:
    "Parallel majority-vote vs. sequential self-revision on real GSM8K questions, token-normalized. " +
    "A live port of the NeurIPS 2026 Education Track notebook; every number comes from a real API call.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" data-theme="dark">
      <body>{children}</body>
    </html>
  );
}
