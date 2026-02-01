/**
 * @file display_driver.c
 * @brief SSD1306 OLED 显示驱动实现
 */

#include "display_driver.h"
#include "driver/i2c.h"
#include "esp_log.h"
#include <string.h>

static const char* TAG = "display";

// 引脚定义
#define OLED_SDA    38
#define OLED_SCL    39
#define OLED_ADDR   0x3C

// 显示缓冲 (128x64 / 8 = 1024 bytes)
static uint8_t frame_buffer[1024];

// 表情位图 (简化为 8x8)
static const uint8_t face_idle[] = {
    0x3C, 0x42, 0xA5, 0x81, 0xA5, 0x99, 0x42, 0x3C  // (-_-)
};

static const uint8_t face_curious[] = {
    0x3C, 0x42, 0xA5, 0x81, 0xBD, 0x81, 0x42, 0x3C  // (O_O)
};

static const uint8_t face_listening[] = {
    0x3C, 0x42, 0xA5, 0x81, 0xA5, 0xBD, 0x42, 0x3C  // (o_o)?
};

static const uint8_t face_alert[] = {
    0x3C, 0x42, 0xBD, 0x81, 0xBD, 0x81, 0x42, 0x3C  // (O_O)!
};

static const uint8_t face_happy[] = {
    0x3C, 0x42, 0xA5, 0x81, 0x99, 0xA5, 0x42, 0x3C  // (^_^)
};

static const uint8_t face_sleepy[] = {
    0x3C, 0x42, 0x81, 0x81, 0x99, 0x81, 0x42, 0x3C  // (-.-)
};

// 发送命令
static esp_err_t oled_write_cmd(uint8_t cmd) {
    i2c_cmd_handle_t link = i2c_cmd_link_create();
    i2c_master_start(link);
    i2c_master_write_byte(link, (OLED_ADDR << 1) | I2C_MASTER_WRITE, true);
    i2c_master_write_byte(link, 0x00, true);
    i2c_master_write_byte(link, cmd, true);
    i2c_master_stop(link);
    esp_err_t ret = i2c_master_cmd_begin(I2C_NUM_0, link, pdMS_TO_TICKS(100));
    i2c_cmd_link_delete(link);
    return ret;
}

// 发送数据
static esp_err_t oled_write_data(uint8_t* data, size_t len) {
    i2c_cmd_handle_t link = i2c_cmd_link_create();
    i2c_master_start(link);
    i2c_master_write_byte(link, (OLED_ADDR << 1) | I2C_MASTER_WRITE, true);
    i2c_master_write_byte(link, 0x40, true);
    i2c_master_write(link, data, len, true);
    i2c_master_stop(link);
    esp_err_t ret = i2c_master_cmd_begin(I2C_NUM_0, link, pdMS_TO_TICKS(100));
    i2c_cmd_link_delete(link);
    return ret;
}

esp_err_t display_init(void) {
    // 初始化 I2C
    i2c_config_t conf = {
        .mode = I2C_MODE_MASTER,
        .sda_io_num = OLED_SDA,
        .scl_io_num = OLED_SCL,
        .sda_pullup_en = GPIO_PULLUP_ENABLE,
        .scl_pullup_en = GPIO_PULLUP_ENABLE,
        .master.clk_speed = 400000,
    };
    ESP_ERROR_CHECK(i2c_param_config(I2C_NUM_0, &conf));
    ESP_ERROR_CHECK(i2c_driver_install(I2C_NUM_0, conf.mode, 0, 0, 0));

    // 初始化 SSD1306
    oled_write_cmd(0xAE);  // Display OFF
    oled_write_cmd(0x20);  // Memory mode
    oled_write_cmd(0x00);  // Horizontal addressing
    oled_write_cmd(0xB0);  // Page start
    oled_write_cmd(0xC8);  // COM scan direction
    oled_write_cmd(0x00);  // Low column
    oled_write_cmd(0x10);  // High column
    oled_write_cmd(0x40);  // Start line
    oled_write_cmd(0x81);  // Contrast
    oled_write_cmd(0xFF);
    oled_write_cmd(0xA1);  // Segment remap
    oled_write_cmd(0xA6);  // Normal display
    oled_write_cmd(0xA8);  // Multiplex ratio
    oled_write_cmd(0x3F);
    oled_write_cmd(0xA4);  // Output follows RAM
    oled_write_cmd(0xD3);  // Display offset
    oled_write_cmd(0x00);
    oled_write_cmd(0xD5);  // Clock divide
    oled_write_cmd(0xF0);
    oled_write_cmd(0xD9);  // Pre-charge
    oled_write_cmd(0x22);
    oled_write_cmd(0xDA);  // COM pins
    oled_write_cmd(0x12);
    oled_write_cmd(0xDB);  // VCOMH
    oled_write_cmd(0x20);
    oled_write_cmd(0x8D);  // Charge pump
    oled_write_cmd(0x14);
    oled_write_cmd(0xAF);  // Display ON

    display_clear();

    ESP_LOGI(TAG, "Display initialized");
    return ESP_OK;
}

void display_clear(void) {
    memset(frame_buffer, 0, sizeof(frame_buffer));

    oled_write_cmd(0x21);  // Column address
    oled_write_cmd(0);
    oled_write_cmd(127);
    oled_write_cmd(0x22);  // Page address
    oled_write_cmd(0);
    oled_write_cmd(7);

    oled_write_data(frame_buffer, sizeof(frame_buffer));
}

// 绘制放大的表情
static void draw_face_scaled(const uint8_t* face, int scale) {
    memset(frame_buffer, 0, sizeof(frame_buffer));

    int start_x = 64 - (8 * scale / 2);
    int start_y = 32 - (8 * scale / 2);

    for (int row = 0; row < 8; row++) {
        for (int col = 0; col < 8; col++) {
            bool on = (face[row] >> (7 - col)) & 1;
            if (on) {
                for (int dy = 0; dy < scale; dy++) {
                    for (int dx = 0; dx < scale; dx++) {
                        int x = start_x + col * scale + dx;
                        int y = start_y + row * scale + dy;

                        if (x >= 0 && x < 128 && y >= 0 && y < 64) {
                            int page = y / 8;
                            int bit = y % 8;
                            int idx = page * 128 + x;
                            frame_buffer[idx] |= (1 << bit);
                        }
                    }
                }
            }
        }
    }
}

void display_show_state(pet_state_t state) {
    const uint8_t* face;

    switch (state) {
        case STATE_CURIOUS:
            face = face_curious;
            break;
        case STATE_LISTENING:
            face = face_listening;
            break;
        case STATE_ALERT:
            face = face_alert;
            break;
        case STATE_HAPPY:
            face = face_happy;
            break;
        case STATE_SLEEPY:
            face = face_sleepy;
            break;
        default:
            face = face_idle;
    }

    // 放大 4 倍显示
    draw_face_scaled(face, 4);

    oled_write_cmd(0x21);
    oled_write_cmd(0);
    oled_write_cmd(127);
    oled_write_cmd(0x22);
    oled_write_cmd(0);
    oled_write_cmd(7);

    oled_write_data(frame_buffer, sizeof(frame_buffer));
}
