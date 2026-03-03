"""音效系统 - 合成音效，无需外部音频文件"""
from __future__ import annotations

import math
import wave
import io
import numpy as np


class AudioManager:
    """音频管理器 - 使用程序生成音效"""
    
    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self.sounds: dict[str, np.ndarray] = {}
        self.sample_rate = 44100
        
        if enabled:
            try:
                import pygame
                pygame.mixer.init(frequency=self.sample_rate, size=-16, channels=1)
                self._generate_sounds()
                self.available = True
            except Exception:
                self.available = False
        else:
            self.available = False
    
    def _generate_sounds(self) -> None:
        """生成所有音效"""
        # 成功音效 - 上升音阶
        self.sounds['success'] = self._generate_tone_sequence(
            [(523.25, 0.1), (659.25, 0.1), (783.99, 0.1), (1046.50, 0.3)],
            waveform='sine'
        )
        
        # 失败音效 - 下降音阶
        self.sounds['fail'] = self._generate_tone_sequence(
            [(523.25, 0.1), (440.00, 0.1), (349.23, 0.1), (261.63, 0.3)],
            waveform='sawtooth'
        )
        
        # 碰撞音效 - 噪声短促
        self.sounds['collision'] = self._generate_noise(0.15, decay=0.9)
        
        # 推动音效 - 低频短促
        self.sounds['push'] = self._generate_tone(200, 0.1, waveform='square', decay=0.8)
        
        # 按钮音效 - 高频短促
        self.sounds['button'] = self._generate_tone(800, 0.05, waveform='sine')
        
        # 步进音效 - 非常短促的点击声
        self.sounds['step'] = self._generate_tone(400, 0.02, waveform='square', volume=0.1)
    
    def _generate_tone(self, frequency: float, duration: float, 
                       waveform: str = 'sine', decay: float = 1.0,
                       volume: float = 0.3) -> np.ndarray:
        """生成单音"""
        t = np.linspace(0, duration, int(self.sample_rate * duration), False)
        
        if waveform == 'sine':
            wave = np.sin(2 * np.pi * frequency * t)
        elif waveform == 'square':
            wave = np.sign(np.sin(2 * np.pi * frequency * t))
        elif waveform == 'sawtooth':
            wave = 2 * (t * frequency - np.floor(t * frequency + 0.5))
        else:
            wave = np.sin(2 * np.pi * frequency * t)
        
        # 应用衰减
        envelope = np.exp(-t * (1 - decay) * 5) if decay < 1 else np.ones_like(t)
        wave = wave * envelope * volume
        
        # 转换为16位整数
        return (wave * 32767).astype(np.int16)
    
    def _generate_tone_sequence(self, notes: list[tuple[float, float]], 
                                 waveform: str = 'sine') -> np.ndarray:
        """生成音序"""
        waves = []
        for freq, duration in notes:
            waves.append(self._generate_tone(freq, duration, waveform))
        return np.concatenate(waves)
    
    def _generate_noise(self, duration: float, decay: float = 0.9) -> np.ndarray:
        """生成噪声"""
        samples = int(self.sample_rate * duration)
        noise = np.random.uniform(-1, 1, samples)
        t = np.linspace(0, duration, samples, False)
        envelope = np.exp(-t * (1 - decay) * 10)
        noise = noise * envelope * 0.3
        return (noise * 32767).astype(np.int16)
    
    def play(self, sound_name: str) -> None:
        """播放音效"""
        if not self.available or sound_name not in self.sounds:
            return
        
        try:
            import pygame
            sound_array = self.sounds[sound_name]
            sound = pygame.sndarray.make_sound(sound_array)
            sound.play()
        except Exception:
            pass  # 静音模式下忽略错误
    
    def set_enabled(self, enabled: bool) -> None:
        """设置音效开关"""
        self.enabled = enabled
