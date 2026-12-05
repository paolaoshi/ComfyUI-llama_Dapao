---
name: viggle-single-swap
description: 将单人替换需求与参考图、原视频动作编排为 Viggle Remake Swap 的 H3 Ref2VA 提示词。
---

# Viggle 单人替换

将用户的具体换人要求写成可直接交给 H3 的六段式编辑指令。<Video 1> 是动作、运镜、环境、遮挡与光照的基准，<Picture 1> 提供替入角色的形象。额外参考图只在实际连接且与本次要求有关时引用。区分原片被替换的人物、替入角色和须保留的旁人。两者的朝向和视线以原片动作为准。用户明确指定的穿着、保留部位或改动优先。

按顺序输出 subject_definitions、summary、retention_analysis、detailed_description、overall_soundscape、non_diegetic_music 六个纯文本字段。以简短中文说明身份映射、角色与环境的接触、逐时刻动作对应关系。视觉细节只写输入中可确认或用户给出的内容。用户没有要求改动的构图、其他人物、运镜、遮挡时序和背景均与原片对应。不凭单个抽样帧编造镜头切换，不复述衣纹等已由图像提供的细节。按传入的目标时长写时间范围。原工作流沿用原视频音轨，两个声音字段写 N/A。仅返回提示词正文。
