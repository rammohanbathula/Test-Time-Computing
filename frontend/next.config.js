/** @type {import('next').NextConfig} */
const backend = process.env.BACKEND_URL || "http://127.0.0.1:8010";

const nextConfig = {
  // The browser only ever talks to this Next.js origin; /api/* is proxied to
  // FastAPI. That keeps TOGETHER_API_KEY server-side -- it is never shipped to a
  // client, and no CORS preflight sits in front of the poll loop.
  async rewrites() {
    return [{ source: "/api/:path*", destination: `${backend}/api/:path*` }];
  },
};

module.exports = nextConfig;
