class ApostateLLM < Formula
  desc "Node launcher for the apostate-llm Python CLI"
  homepage "https://github.com/GitNotSoHub/apostate"
  url "https://registry.npmjs.org/apostate-llm/-/apostate-llm-0.0.1.tgz"
  sha256 "73CE50E6ABDD4E76B2E13D10A9D52024E6C455D1E2ED8F23F20114FEF6F581B3"
  license "MIT"
  depends_on "node"

  def install
    (buildpath/"package").install
    chmod 0755, "package/bin/apostate.js"
    bin.install "package/bin/apostate.js"
  end

  test do
    assert_match "apostate", shell_output("#{bin}/apostate --version")
  end
end

