"""Unit tests for HTML noise removal, metadata extraction, and image context linkage."""

from __future__ import annotations

from datetime import datetime, timezone

from ingestion.extractor import ArticleExtractor


SAMPLE_HTML = """<!DOCTYPE html>
<html>
<head>
  <title>Webhook Retries | Example Docs</title>
  <script>console.log('tracking');</script>
  <style>.ad { display: block; }</style>
</head>
<body>
  <header class="site-header">
    <nav role="navigation"><a href="/home">Home</a><a href="/pricing">Pricing</a></nav>
  </header>
  <div class="ad">Buy Enterprise Plan Now!</div>
  <section class="help-center">
    <section class="main">
      <article id="article-body" class="article-body">
        <h1 class="post-title heading">Configure Webhook Retries</h1>
        <p>Webhooks notify external systems when member events occur.</p>

        <h2>Prerequisites</h2>
        <p>Before enabling retries, confirm the following requirements:</p>
        <ul>
          <li>Admin API access enabled</li>
          <li>HTTPS endpoint returning 2xx status codes</li>
        </ul>

        <h2>Retry Schedule</h2>
        <p>Navigate to Developer Settings and open the Webhooks tab.</p>
        <p><img src="/assets/webhook-settings.png" alt="Webhooks tab screenshot" /></p>
        <p>Click Save Changes to activate exponential backoff.</p>

        <h3>Backoff Matrix</h3>
        <table>
          <thead>
            <tr><th>Attempt</th><th>Delay</th><th>Behavior</th></tr>
          </thead>
          <tbody>
            <tr><td>1</td><td>30 seconds</td><td>Immediate retry</td></tr>
            <tr><td>2</td><td>5 minutes</td><td>Queued retry</td></tr>
          </tbody>
        </table>

        <h3>Step-by-Step Verification</h3>
        <ol>
          <li>Send a test event</li>
          <li>Verify HTTP 200 in delivery logs
            <ul><li>Check timestamp header</li></ul>
          </li>
        </ol>
      </article>
    </section>
    <section class="sidebar">
      <div class="related-articles">Related: Billing FAQ</div>
    </section>
  </section>
  <footer class="site-footer">Copyright 2026 Example Inc.</footer>
</body>
</html>
"""


def test_extractor_strips_noise_and_extracts_structure_and_metadata() -> None:
    extractor = ArticleExtractor()
    ts = datetime(2026, 12, 11, 9, 0, tzinfo=timezone.utc)
    article = extractor.extract(
        SAMPLE_HTML,
        source_url="https://support.brilliantdirectories.com/support/solutions/articles/5000558999-configure-webhook-retries",
        lastmod="2026-12-01T10:00:00+00:00",
        ingested_at=ts,
    )

    assert article.article_id == "5000558999"
    assert article.article_title == "Configure Webhook Retries"
    assert article.lastmod == "2026-12-01T10:00:00+00:00"
    assert article.ingested_at == ts
    assert len(article.content_sha256) == 64

    # Noise stripped cleanly
    assert "Buy Enterprise Plan Now" not in article.body_text
    assert "Related: Billing FAQ" not in article.body_text
    assert "Copyright 2026 Example Inc." not in article.body_text
    assert "console.log" not in article.body_text

    # Headings hierarchy preserved
    heading_texts = [h.text for h in article.headings]
    assert heading_texts == [
        "Configure Webhook Retries",
        "Prerequisites",
        "Retry Schedule",
        "Backoff Matrix",
        "Step-by-Step Verification",
    ]
    assert article.headings[3].path == [
        "Configure Webhook Retries",
        "Retry Schedule",
        "Backoff Matrix",
    ]

    # Lists (unordered + ordered with nested sub-item) and tables preserved
    assert len(article.lists) == 2
    assert article.lists[0].ordered is False
    assert article.lists[0].items == [
        "Admin API access enabled",
        "HTTPS endpoint returning 2xx status codes",
    ]
    assert article.lists[1].ordered is True
    assert "1. Send a test event" in article.lists[1].text
    assert "  - Check timestamp header" in article.lists[1].text

    assert len(article.tables) == 1
    assert article.tables[0].headers == ["Attempt", "Delay", "Behavior"]
    assert len(article.tables[0].rows) == 2
    assert "| Attempt | Delay | Behavior |" in article.tables[0].markdown


def test_extractor_preserves_image_position_and_surrounding_text() -> None:
    extractor = ArticleExtractor()
    article = extractor.extract(
        SAMPLE_HTML,
        source_url="https://support.brilliantdirectories.com/support/solutions/articles/5000558999-configure-webhook-retries",
    )

    assert len(article.images) == 1
    img = article.images[0]
    assert img.image_url == "https://support.brilliantdirectories.com/assets/webhook-settings.png"
    assert img.alt_text == "Webhooks tab screenshot"
    assert img.section_heading == "Retry Schedule"
    assert img.heading_hierarchy == ["Configure Webhook Retries", "Retry Schedule"]
    assert img.preceding_text == "Navigate to Developer Settings and open the Webhooks tab."
    assert img.following_text == "Click Save Changes to activate exponential backoff."
    assert "Navigate to Developer Settings" in img.surrounding_context
    assert "Click Save Changes" in img.surrounding_context
    assert article.blocks[img.inline_position].block_type == "image"
