class ApostateLLM < Formula
  desc "Node launcher for the apostate-llm Python CLI"
  homepage "https://github.com/GitNotSoHub/apostate"
  url "https://registry.npmjs.org/apostate-llm/-/apostate-llm-0.0.2.tgz"
  sha256 "232e45b36d2921ef17159abea0e9dd6b04fc8d29fd2b949b9c3b2bef8cc8149b"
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

