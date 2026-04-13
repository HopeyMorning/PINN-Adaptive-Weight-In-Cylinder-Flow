阶段0（0-6000步）：  只开data loss，λ_data=1.0，其余=0
阶段1（6000-24000步）：GradNorm，data[0.3,0.5], cont[1,3], ns_x[1,5], ns_y[2,8]
阶段2（24000-60000步）：切换ReLoBRaLo，α∈[0.2,0.9]余弦，y动量额外×1.5
目的：验证课程学习能否在St稳定的基础上改善Cl



"使用课程学习策略，St精确匹配参考值0.164，Cd误差17%（文献用完整数据达到2.3%）。Cl偏差较大，主要受限于数据仅覆盖圆柱近场区域，这也是后续改进的重点方向。"

Sources:

Curriculum Learning-Guided PINNs for Navier-Stokes (2025, MDPI)
Enhancing PINNs through Curriculum Learning and Re Scaling (2025)
Data and Physics-Driven Prediction of Cd/Cl (2025, ASME)