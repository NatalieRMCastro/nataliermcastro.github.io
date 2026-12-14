---
layout: post
title: "New Horizons in Conservation Convening: Taking the Pulse"
date: 2026-05-07
categories: projects
published: true
in_feed: true
excerpt: "On May 7, 2026, I had the opportunity to speak at the New Horizons in Conservation Convening at Yale University."
---

{% assign photo = site.static_files | where: "path", "/assets/images/yale-talk.jpg" | first %}
{% assign slides = site.static_files | where: "path", "/assets/yale-talk-slides.pdf" | first %}

<section style="display: flow-root;">
  <p>
    {% if photo %}
    <span class="image left"><img src="{{ photo.path | relative_url }}" alt="Photo from Natalie Castro’s talk at Yale University"></span>
    {% endif %}
    On May 7, 2026, I had the opportunity to speak at Yale University.
  </p>
</section>

{% if slides %}
<section aria-labelledby="presentation-slides">
  <h3 id="presentation-slides">Presentation slides</h3>
  <p><a href="{{ slides.path | relative_url }}">Open slides as PDF</a></p>
  <iframe
    src="{{ slides.path | relative_url }}"
    title="Slides from Natalie Castro’s talk at Yale University"
    loading="lazy"
    style="width: 100%; height: 75vh; min-height: 24rem; border: 0;">
  </iframe>
</section>
{% endif %}
