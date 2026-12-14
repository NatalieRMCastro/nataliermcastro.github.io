---
layout: post
title: "New Horizons in Conservation Convening: Taking the Pulse"
date: 2026-05-07
categories: projects
published: true
in_feed: true
excerpt: "On May 7, 2026, I had the opportunity to speak at the New Horizons in Conservation Convening at Yale University."
---

{% assign photo = site.static_files | where: "path", "/assets/images/yale-talk.jpeg" | first %}
{% assign slides = site.static_files | where: "path", "/assets/yale-talk-slides.pdf" | first %}

<section style="display: flow-root;">
  <p>
    {% if photo %}
    <span class="image left"><img src="{{ photo.path | relative_url }}" alt="Photo from Natalie Castro’s talk at Yale University"></span>
    {% endif %}
    On May 7, 2026, I had the opportunity to speak at Yale University's New Horizons for Conservation Convening. I presented a paper which I co-authored, <a href="https://firstmonday.org/ojs/index.php/fm/article/view/14335">"Taking the Pulse: Exploring Bluesky users’ perception of workers’ rights and climate change on International Workers Day"</a>. 
  </p>

<p> <em>Abstract:</em> Climate change is affecting workers and shaping labor trends. According to the International Labor Organization and the World Economic Forum, an estimated 2.4 billion workers are vulnerable to health risks exacerbated by climate change, which represents about 70 percent of the planet’s active workforce. How segments of the public view climate change, worker rights, and their intersection is critical to consider, given that public trends can shape political will. Given the ubiquity of social media, we focus on online publics. Specifically, we focus on a lesser-studied platform: Bluesky users. This is a relatively new social media platform, one which those who often eschew other platforms occupy. Less is also known about audiences who use this platform, and even less about how they view labor issues and climate change. Here, we use audience topic modeling and sentiment analysis to explore what Bluesky publics think about climate change and labor. That is, we select a key day in the labor movement: May Day 2025, a historic day devoted to celebrating labor. We examined 9,697 posts on May Day to identify the main themes and views expressed by Bluesky users. We discovered that more posts discussed climate change as a stand-alone topic (79 percent) than workers as a stand-alone topic (18 percent) on this day. Ironically, when we looked at posts about worker themes and climate change together, these were some of the least mentioned terms (2 percent). This suggests that while Bluesky users were thinking about these issues separately, a tiny percentage were considering both these issues. This finding has implications for labor and climate advocates, particularly those who work at the intersection of these two issues.
  </p>
</section>

{% if slides %}
<section aria-labelledby="presentation-slides">
  <h3 id="presentation-slides">Presentation Slides</h3>
  <p><a href="{{ slides.path | relative_url }}">Open slides as PDF</a></p>
  <iframe
    src="{{ slides.path | relative_url }}"
    title="Slides from Natalie Castro’s talk at Yale University"
    loading="lazy"
    style="width: 100%; height: 75vh; min-height: 24rem; border: 0;">
  </iframe>
</section>
{% endif %}
