/* SPDX-License-Identifier: Apache-2.0
 *
 * test_ocr_jni_mock.h — Minimal Clean-Room JNI 1.6 Mock Header for src_ocr/ Unit Tests
 *
 * Enables compiling & testing src_ocr/harmony_ocr_jni.c directly from src_ocr/test_ocr_unit.c
 * with strict ART CheckJNI pending-exception enforcement and TSan concurrency stress.
 */

#ifndef Q4_OCR_TEST_JNI_MOCK_H
#define Q4_OCR_TEST_JNI_MOCK_H

#include <stdint.h>

#define JNIEXPORT
#define JNICALL

#define JNI_FALSE       0u
#define JNI_TRUE        1u
#define JNI_OK          0
#define JNI_ERR         (-1)
#define JNI_ABORT       2
#define JNI_VERSION_1_6 0x00010006

typedef uint8_t  jboolean;
typedef int8_t   jbyte;
typedef uint16_t jchar;
typedef int32_t  jint;
typedef int64_t  jlong;
typedef int32_t  jsize;

typedef void    *jobject;
typedef jobject  jclass;
typedef jobject  jstring;
typedef jobject  jarray;
typedef jarray   jbyteArray;

struct JNINativeInterface_;
typedef const struct JNINativeInterface_ *JNIEnv;

struct JNIInvokeInterface_;
typedef const struct JNIInvokeInterface_ *JavaVM;

struct JNIInvokeInterface_ {
    jint (JNICALL *GetEnv)(JavaVM *vm, void **penv, jint version);
};

struct JNINativeInterface_ {
    jclass        (JNICALL *FindClass)(JNIEnv *env, const char *name);
    jobject       (JNICALL *NewGlobalRef)(JNIEnv *env, jobject lobj);
    void          (JNICALL *DeleteGlobalRef)(JNIEnv *env, jobject gref);
    void          (JNICALL *DeleteLocalRef)(JNIEnv *env, jobject obj);
    jboolean      (JNICALL *ExceptionCheck)(JNIEnv *env);
    void          (JNICALL *ExceptionClear)(JNIEnv *env);
    jstring       (JNICALL *NewString)(JNIEnv *env, const jchar *unicode, jsize len);
    jsize         (JNICALL *GetStringLength)(JNIEnv *env, jstring str);
    const jchar  *(JNICALL *GetStringChars)(JNIEnv *env, jstring str, jboolean *isCopy);
    void          (JNICALL *ReleaseStringChars)(JNIEnv *env, jstring str, const jchar *chars);
    jsize         (JNICALL *GetArrayLength)(JNIEnv *env, jarray array);
    jbyte        *(JNICALL *GetByteArrayElements)(JNIEnv *env, jbyteArray array, jboolean *isCopy);
    void          (JNICALL *ReleaseByteArrayElements)(JNIEnv *env, jbyteArray array, jbyte *elems, jint mode);
};

#endif /* Q4_OCR_TEST_JNI_MOCK_H */
