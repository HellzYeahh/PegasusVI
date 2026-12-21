// Read the same padded upload rows as CopyTextureRegion. Coordinates are
// physical pixels in a panel-sized viewport, with no filtering or resampling.
ByteAddressBuffer panel : register(t0);
cbuffer Params : register(b0) {
    uint2 origin;
    uint pitch;
    uint packing;
    float transparency;
    float backing;
    float ink;
};

float4 vs_panel(uint id : SV_VertexID) : SV_Position {
    float2 corner = float2((id << 1) & 2, id & 2);
    return float4(corner * float2(2, -2) + float2(-1, 1), 0, 1);
}

float4 ps_panel(float4 pos : SV_Position) : SV_Target {
    uint2 p = uint2(pos.xy) - origin;
    uint address = p.y * pitch + p.x * (packing == 3 ? 8 : 4);
    uint lo = panel.Load(address);
    float3 rgb;
    if (packing == 3) {
        uint hi = panel.Load(address + 4);
        rgb = f16tof32(uint3(lo & 65535, lo >> 16, hi & 65535));
    } else if (packing == 2) {
        rgb = float3(lo & 1023, (lo >> 10) & 1023, (lo >> 20) & 1023) / 1023.0;
    } else {
        rgb = float3(lo & 255, (lo >> 8) & 255, (lo >> 16) & 255) / 255.0;
        if (packing == 1) rgb = rgb.bgr;
    }
    // Preserve bright type, brass rules and controls. Smooth coverage keeps
    // antialiased glyph edges from acquiring a hard key color outline.
    float coverage = smoothstep(backing, ink, max(rgb.r, max(rgb.g, rgb.b)));
    return float4(rgb, 1.0 - transparency * (1.0 - coverage));
}
