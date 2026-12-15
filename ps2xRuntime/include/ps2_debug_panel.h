#ifndef PS2_DEBUG_PANEL_H
#define PS2_DEBUG_PANEL_H

class PS2Runtime;

// The debug panel (F1) is open: the window repaints every pass while it is.
bool ps2xDebugPanelVisible();
void ps2xSetDebugPanelVisible(bool visible);

class PS2DebugPanel
{
public:
    void initialize();
    void shutdown();
    void draw(PS2Runtime &runtime);

    bool isVisible() const { return m_visible; }
    void setVisible(bool visible)
    {
        m_visible = visible;
        ps2xSetDebugPanelVisible(visible);
    }
    void toggleVisible() { setVisible(!m_visible); }

private:
    bool m_initialized = false;
    bool m_visible = false; // F1 shows it (it sat over a corner of the picture)
    bool m_showRegisters = true;
    unsigned int m_memoryAddress = 0x00100000u;
    unsigned int m_memoryBytes = 0x100u;
};

#endif // PS2_DEBUG_PANEL_H
