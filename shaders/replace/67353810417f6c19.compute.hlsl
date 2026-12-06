// 67353810417f6c19, compute: CS_CalcRTClassificationListCounts. Counts, per group of 1024 of the screen's
// 16 x 16 tiles, the tiles in each class of the ray-traced shadow lists: one thread a tile. Its console code
// is CS_CalcRasterClassificationListCounts's (eae3498e6553afa8) but for the classes of a tile's word
// (0x13c-0x274 here, 0x13c-0x284 there), so from 0x27c on its addresses are 0x10 lower. The program and what
// this file keeps and leaves of it: classification_list_counts.hlsli; its classes: rt_tile_classes.hlsli.

#include "rt_tile_classes.hlsli"

uint classes(uint word, uint s8) { return rt_tile_classes(word, s8); }

#include "classification_list_counts.hlsli"
