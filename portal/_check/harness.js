/* Throwaway check page for the floating player. Not part of the site. */
function show(id) { ["#upload", "#progress", "#error", "#results"].forEach((s) => ($(s).hidden = s !== id)); }
const makeReport = function makeReport() {
  const cats = [
    { id: "insult", label: "Insult", group: "harm", group_label: "Harm", peak: 0.8, mean: 0.2, severity: "high", flagged_segments: 3, prevalence: 0.1,
      evidence: [{ start: 95, time: "01:35", score: 0.8, speaker: "SPEAKER_00", text: "A rude remark near the end", segment_id: 38 }] },
    { id: "joy", label: "Joy", group: "prosocial", group_label: "Prosocial", peak: 0.4, mean: 0.1, severity: "low", flagged_segments: 1, prevalence: 0.05, evidence: [] },
  ];
  const segments = Array.from({ length: 40 }, (_, i) => ({ id: i, start: i * 3, end: i * 3 + 3, speaker: i % 2 ? "SPEAKER_01" : "SPEAKER_00",
    text: `Line ${i + 1}: this is what was said at this moment of the sample video, translated into English.`,
    original_text: "یہ ایک مثال ہے", valence: (i % 5 - 2) / 3, categories: { insult: i === 31 ? 0.8 : 0.1 } }));
  return {
    meta: { filename: "sample-interview.mp4", duration: 120, language: "ur", translated: true, has_video: true, modalities: { face: true, visual_content: true } },
    overall: { risk_score: 42, risk_level: "medium", summary: "A sample report used to check the floating player.", flags: [{ id: "insult", label: "Insult", peak: 0.8 }],
      speakers: [{ id: "SPEAKER_00", share: 0.5, risk_score: 40, categories: [] }, { id: "SPEAKER_01", share: 0.5, risk_score: 20, categories: [] }],
      categories: cats, emotions: { fused: { joy: 0.2, anger: 0.4 }, text_detailed: [{ label: "anger", score: 0.4 }] }, thresholds: { medium: 0.55 } },
    segments,
  };
};
mediaUrl = "/_check/test.mp4"; render(makeReport());
