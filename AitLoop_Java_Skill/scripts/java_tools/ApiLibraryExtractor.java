import com.github.javaparser.*;
import com.github.javaparser.ast.*;
import com.github.javaparser.ast.body.*;
import com.github.javaparser.ast.comments.*;
import com.github.javaparser.ast.nodeTypes.NodeWithJavadoc;
import com.github.javaparser.ast.nodeTypes.NodeWithModifiers;
import com.github.javaparser.ast.type.*;

import java.io.*;
import java.nio.charset.*;
import java.nio.file.*;
import java.util.*;

public class ApiLibraryExtractor {

  static String readFile(String path) throws IOException {
    byte[] bytes = Files.readAllBytes(Paths.get(path));
    return new String(bytes, StandardCharsets.UTF_8);
  }

  static boolean isCoreJavaFile(String relPath) {
    String s = relPath.replace('\\', '/').toLowerCase();
    String[] badParts = new String[] {
      "/src/test/",
      "/test/",
      "/tests/",
      "/testing/",
      "/src/it/",
      "/integrationtest/",
      "/integration-test/",
      "/target/",
      "/build/",
      "/out/",
      "/generated/",
      "/gen/",
      "/bin/",
      "/dist/",
      "/.git/",
      "/node_modules/",
      "/vendor/"
    };
    for (String bp : badParts) {
      if (s.contains(bp)) return false;
    }
    return true;
  }

  static String pseudoPkgFromRelPath(String relPath) {
    int lastSlash = relPath.lastIndexOf('/');
    String relDir = lastSlash >= 0 ? relPath.substring(0, lastSlash) : "";
    String fileStem = relPath;
    if (lastSlash >= 0) fileStem = relPath.substring(lastSlash + 1);
    if (fileStem.endsWith(".java")) fileStem = fileStem.substring(0, fileStem.length() - 5);
    return (relDir.isEmpty() ? fileStem : (relDir + "/" + fileStem)).replace('/', '.');
  }

  static String sliceLines(List<String> lines, int beginLine, int endLine) {
    // 1-indexed inclusive
    if (beginLine < 1) beginLine = 1;
    if (endLine > lines.size()) endLine = lines.size();
    if (beginLine > endLine) return "";
    StringBuilder sb = new StringBuilder();
    for (int i = beginLine; i <= endLine; i++) {
      sb.append(lines.get(i - 1));
      if (i != endLine) sb.append("\n");
    }
    return sb.toString();
  }

  static String firstSegmentBefore(String code, char ch) {
    if (code == null) return "";
    int idx = code.indexOf(ch);
    if (idx < 0) return code.trim();
    return code.substring(0, idx).trim();
  }

  static String signatureLineForName(String preBody, String name) {
    if (preBody == null) return "";
    if (name == null) name = "";
    String s = preBody.replace("\r\n", "\n").replace("\r", "\n");
    String[] ls = s.split("\n", -1);

    java.util.function.Function<String, String> stripInline = (String line) -> {
      if (line == null) return "";
      String t = line.trim();
      while (t.startsWith("@")) {
        int sp = -1;
        for (int k = 0; k < t.length(); k++) {
          if (Character.isWhitespace(t.charAt(k))) {
            sp = k;
            break;
          }
        }
        if (sp < 0) return "";
        t = t.substring(sp).trim();
      }
      return t;
    };

    int startIdx = -1;
    for (int i = 0; i < ls.length; i++) {
      String t = stripInline.apply(ls[i]);
      if (t.isEmpty()) continue;
      if (!name.isEmpty() && t.contains(name)) {
        startIdx = i;
        break;
      }
    }
    if (startIdx < 0) {
      // If we didn't find the method name on a non-annotation line, start from the first non-annotation line.
      for (int i = 0; i < ls.length; i++) {
        String t = stripInline.apply(ls[i]);
        if (t.isEmpty()) continue;
        startIdx = i;
        break;
      }
    }
    if (startIdx < 0) return "";

    StringBuilder sb = new StringBuilder();
    int parenDepth = 0;
    boolean sawParen = false;
    for (int i = startIdx; i < ls.length; i++) {
      String t = stripInline.apply(ls[i]);
      if (t.isEmpty()) continue;

      if (sb.length() > 0) sb.append(" ");
      sb.append(t);

      // Track parentheses balance to know when parameters end.
      for (int j = 0; j < t.length(); j++) {
        char c = t.charAt(j);
        if (c == '(') {
          parenDepth++;
          sawParen = true;
        } else if (c == ')') {
          parenDepth = Math.max(0, parenDepth - 1);
        }
      }

      if (t.contains("{") || t.contains(";")) break;
      if (sawParen && parenDepth == 0 && t.contains(")")) break;
    }

    return sb.toString().trim();
  }

  static String firstSegmentBeforeAny(String code, char ch1, char ch2) {
    if (code == null) return "";
    int i1 = code.indexOf(ch1);
    int i2 = code.indexOf(ch2);
    int idx;
    if (i1 < 0 && i2 < 0) idx = -1;
    else if (i1 < 0) idx = i2;
    else if (i2 < 0) idx = i1;
    else idx = Math.min(i1, i2);
    if (idx < 0) return code.trim();
    return code.substring(0, idx).trim();
  }

  static String cleanDoc(String raw) {
    if (raw == null) return "";
    String s = raw.trim();
    if (s.startsWith("//")) {
      // LineComment toString() includes leading //
      s = s.substring(2);
    }
    if (s.startsWith("/**")) {
      s = s.substring(3);
    } else if (s.startsWith("/*")) {
      s = s.substring(2);
    }
    if (s.endsWith("*/")) {
      s = s.substring(0, s.length() - 2);
    }
    String[] ls = s.split("\\R", -1);
    List<String> out = new ArrayList<>();
    for (String ln : ls) {
      String t = ln.trim();
      if (t.startsWith("*")) t = t.substring(1).trim();
      out.add(t);
    }
    return String.join("\n", out).trim();
  }

  static String stripLeadingAnnotations(String sig) {
    if (sig == null) return "";
    String s = sig.replace("\r\n", "\n").replace("\r", "\n");
    int i = 0;
    while (true) {
      while (i < s.length() && Character.isWhitespace(s.charAt(i))) i++;
      if (i >= s.length() || s.charAt(i) != '@') break;

      int nextNl = s.indexOf('\n', i);
      int nextSp = -1;
      for (int j = i; j < s.length(); j++) {
        char c = s.charAt(j);
        if (Character.isWhitespace(c)) {
          nextSp = j;
          break;
        }
      }

      int cut;
      if (nextNl >= 0 && (nextSp < 0 || nextNl < nextSp)) {
        // annotation occupies its own line
        cut = nextNl + 1;
      } else if (nextSp >= 0) {
        // inline annotation(s): try to skip through matching parens if present, else to first whitespace
        int paren = s.indexOf('(', i);
        if (paren >= 0 && paren < nextSp) {
          int depth = 0;
          int k = paren;
          for (; k < s.length(); k++) {
            char c = s.charAt(k);
            if (c == '(') depth++;
            else if (c == ')') {
              depth--;
              if (depth == 0) {
                k++;
                break;
              }
            }
          }
          while (k < s.length() && Character.isWhitespace(s.charAt(k))) k++;
          cut = k;
        } else {
          cut = nextSp;
          while (cut < s.length() && Character.isWhitespace(s.charAt(cut))) cut++;
        }
      } else {
        // only annotation token exists
        return "";
      }

      i = cut;
    }
    return s.substring(i).trim();
  }

  static String simpleType(Type t) {
    if (t == null) return "";
    // remove annotations, generics, keep arrays
    if (t.isArrayType()) {
      ArrayType at = t.asArrayType();
      return simpleType(at.getComponentType()) + "[]";
    }
    if (t.isClassOrInterfaceType()) {
      ClassOrInterfaceType ct = t.asClassOrInterfaceType();
      String name = ct.getName().getIdentifier();
      return name;
    }
    if (t.isPrimitiveType()) {
      return t.asPrimitiveType().asString();
    }
    if (t.isVoidType()) {
      return "void";
    }
    if (t.isVarType()) {
      return "var";
    }
    // fallback
    String s = t.asString();
    int idx = s.lastIndexOf('.');
    if (idx >= 0) s = s.substring(idx + 1);
    int g = s.indexOf('<');
    if (g >= 0) s = s.substring(0, g);
    return s;
  }

  static String modifiersToString(NodeWithModifiers<?> n) {
    List<String> ms = new ArrayList<>();
    for (Modifier m : n.getModifiers()) {
      ms.add(m.getKeyword().asString());
    }
    return String.join(" ", ms).trim();
  }

  static String apiKeyForCallable(String pseudoPkg, String qualifiedClass, String name, List<String> paramTypes) {
    String params = String.join(",", paramTypes);
    return pseudoPkg + "::" + qualifiedClass + "#" + name + "(" + params + ")";
  }

  static String apiKeyForField(String pseudoPkg, String qualifiedClass, String fieldName) {
    return pseudoPkg + "::" + qualifiedClass + "." + fieldName;
  }

  static String realPkgFromCompilationUnit(CompilationUnit cu) {
    if (cu == null) return "";
    if (cu.getPackageDeclaration().isPresent()) {
      return cu.getPackageDeclaration().get().getNameAsString();
    }
    return "";
  }

  static String getDocForNode(Node n) {
    if (n == null) return "";
    Optional<Comment> cmt = n.getComment();
    if (cmt.isPresent()) return cleanDoc(cmt.get().toString());
    if (n instanceof NodeWithJavadoc) {
      NodeWithJavadoc<?> nd = (NodeWithJavadoc<?>) n;
      if (nd.getJavadocComment().isPresent()) {
        return cleanDoc(nd.getJavadocComment().get().toString());
      }
    }
    return "";
  }

  static void walkTypes(TypeDeclaration<?> td, String pkgName, String relPath, List<String> lines,
                        List<Map<String, Object>> out, List<String> parentChain) {
    String clsName = td.getNameAsString();

    String qualifiedClass;
    if (parentChain.isEmpty()) {
      qualifiedClass = clsName;
    } else {
      qualifiedClass = String.join(".", parentChain) + "." + clsName;
    }

    List<String> directParents = new ArrayList<>();
    if (td instanceof ClassOrInterfaceDeclaration) {
      ClassOrInterfaceDeclaration c = (ClassOrInterfaceDeclaration) td;
      c.getExtendedTypes().forEach(t -> directParents.add(t.getName().getIdentifier()));
      c.getImplementedTypes().forEach(t -> directParents.add(t.getName().getIdentifier()));
    } else if (td instanceof EnumDeclaration) {
      EnumDeclaration e = (EnumDeclaration) td;
      e.getImplementedTypes().forEach(t -> directParents.add(t.getName().getIdentifier()));
    }

    for (BodyDeclaration<?> bd : td.getMembers()) {
      if (!bd.getRange().isPresent()) continue;
      int begin = bd.getRange().get().begin.line;
      int end = bd.getRange().get().end.line;
      String code = sliceLines(lines, begin, end).trim();
      String doc = getDocForNode(bd);

      if (bd instanceof MethodDeclaration) {
        MethodDeclaration md = (MethodDeclaration) bd;
        String methodName = md.getNameAsString();
        List<String> paramTypes = new ArrayList<>();
        for (Parameter p : md.getParameters()) {
          paramTypes.add(simpleType(p.getType()));
        }
        String sig = md.getDeclarationAsString();

        Map<String, Object> item = new LinkedHashMap<>();
        item.put("api_key", apiKeyForCallable(pkgName, qualifiedClass, methodName, paramTypes));
        item.put("api_class_function_signature", sig);
        item.put("api_class_function_docstring", doc);
        item.put("api_class_function_belong_class", clsName);
        item.put("api_class_function_package", pkgName);
        item.put("api_class_function_source_code", code);
        item.put("api_class_function_direct_parents", directParents);
        item.put("file_path", relPath);
        out.add(item);
      } else if (bd instanceof ConstructorDeclaration) {
        ConstructorDeclaration cd = (ConstructorDeclaration) bd;
        String ctorName = "<init>";
        List<String> paramTypes = new ArrayList<>();
        for (Parameter p : cd.getParameters()) {
          paramTypes.add(simpleType(p.getType()));
        }
        StringBuilder sigb = new StringBuilder();
        String mods = modifiersToString(cd);
        if (!mods.isEmpty()) sigb.append(mods).append(" ");
        sigb.append(cd.getNameAsString());
        sigb.append("(");
        List<String> params = new ArrayList<>();
        for (Parameter p : cd.getParameters()) {
          params.add(p.getType().asString() + " " + p.getNameAsString());
        }
        sigb.append(String.join(", ", params));
        sigb.append(")");
        String sig = sigb.toString().trim();

        Map<String, Object> item = new LinkedHashMap<>();
        item.put("api_key", apiKeyForCallable(pkgName, qualifiedClass, ctorName, paramTypes));
        item.put("api_class_function_signature", sig);
        item.put("api_class_function_docstring", doc);
        item.put("api_class_function_belong_class", clsName);
        item.put("api_class_function_package", pkgName);
        item.put("api_class_function_source_code", code);
        item.put("api_class_function_direct_parents", directParents);
        item.put("file_path", relPath);
        out.add(item);
      } else if (bd instanceof FieldDeclaration) {
        FieldDeclaration fd = (FieldDeclaration) bd;
        for (VariableDeclarator vd : fd.getVariables()) {
          String varName = vd.getNameAsString();
          String left = signatureLineForName(firstSegmentBefore(code, '='), varName);

          Map<String, Object> item = new LinkedHashMap<>();
          item.put("api_key", apiKeyForField(pkgName, qualifiedClass, varName));
          item.put("api_class_variable_signature", left.trim());
          item.put("api_class_variable_docstring", doc);
          item.put("api_class_variable_belong_class", clsName);
          item.put("api_class_variable_package", pkgName);
          item.put("api_class_variable_source_code", code);
          item.put("api_class_variable_direct_parents", directParents);
          item.put("file_path", relPath);
          out.add(item);
        }
      } else if (bd instanceof TypeDeclaration) {
        // nested type; handled below
      }
    }

    List<String> nextChain = new ArrayList<>(parentChain);
    nextChain.add(clsName);

    for (BodyDeclaration<?> bd : td.getMembers()) {
      if (bd instanceof TypeDeclaration) {
        TypeDeclaration<?> nested = (TypeDeclaration<?>) bd;
        walkTypes(nested, pkgName, relPath, lines, out, nextChain);
      }
    }
  }

  static List<Map<String, Object>> extractForOneFile(JavaParser parser, String filePath, String relPath) {
    try {
      String src = readFile(filePath);
      List<String> lines = Arrays.asList(src.split("\\R", -1));

      ParseResult<CompilationUnit> pr = parser.parse(src);
      if (!pr.isSuccessful() || !pr.getResult().isPresent()) {
        return new ArrayList<>();
      }
      CompilationUnit cu = pr.getResult().get();
      String pkgName = realPkgFromCompilationUnit(cu);

      List<Map<String, Object>> out = new ArrayList<>();
      for (TypeDeclaration<?> td : cu.getTypes()) {
        if (!(td instanceof ClassOrInterfaceDeclaration) && !(td instanceof EnumDeclaration)) continue;
        walkTypes(td, pkgName, relPath, lines, out, new ArrayList<>());
      }
      return out;
    } catch (Exception e) {
      return new ArrayList<>();
    }
  }

  public static void main(String[] args) throws Exception {
    if (args.length != 2 && args.length != 1) {
      System.err.println("Usage: ApiLibraryExtractor <java_file> <rel_path>  OR  ApiLibraryExtractor <repo_dir>");
      System.exit(2);
    }

    ParserConfiguration cfg = new ParserConfiguration();
    cfg.setLanguageLevel(ParserConfiguration.LanguageLevel.BLEEDING_EDGE);
    JavaParser parser = new JavaParser(cfg);

    if (args.length == 2) {
      String filePath = args[0];
      String relPath = args[1];
      List<Map<String, Object>> entries = extractForOneFile(parser, filePath, relPath);
      System.out.print(toJson(entries));
      return;
    }

    String repoDir = args[0];
    Path root = Paths.get(repoDir);
    if (!Files.exists(root) || !Files.isDirectory(root)) {
      System.out.print(toJson(new LinkedHashMap<String, Object>()));
      return;
    }

    List<Map<String, Object>> entries = new ArrayList<>();
    List<String> files = new ArrayList<>();
    Files.walk(root)
      .filter(p -> Files.isRegularFile(p) && p.toString().endsWith(".java"))
      .forEach(p -> {
        try {
          String rel = root.relativize(p).toString().replace('\\', '/');
          if (isCoreJavaFile(rel)) files.add(rel);
        } catch (Exception ignored) {}
      });
    Collections.sort(files);
    for (String rel : files) {
      String abs = root.resolve(rel).toString();
      entries.addAll(extractForOneFile(parser, abs, rel));
    }

    Map<String, Object> result = new LinkedHashMap<>();
    result.put("entries", entries);
    System.out.print(toJson(result));
  }

  static String esc(String s) {
    StringBuilder sb = new StringBuilder();
    for (int i = 0; i < s.length(); i++) {
      char c = s.charAt(i);
      switch (c) {
        case '"': sb.append("\\\""); break;
        case '\\': sb.append("\\\\"); break;
        case '\n': sb.append("\\n"); break;
        case '\r': sb.append("\\r"); break;
        case '\t': sb.append("\\t"); break;
        default:
          if (c < 0x20) sb.append(String.format("\\u%04x", (int) c));
          else sb.append(c);
      }
    }
    return sb.toString();
  }

  @SuppressWarnings("unchecked")
  static String toJson(Object obj) {
    if (obj == null) return "null";
    if (obj instanceof String) return "\"" + esc((String) obj) + "\"";
    if (obj instanceof Number || obj instanceof Boolean) return obj.toString();
    if (obj instanceof Map) {
      StringBuilder sb = new StringBuilder();
      sb.append("{");
      boolean first = true;
      for (Map.Entry<Object, Object> e : ((Map<Object, Object>) obj).entrySet()) {
        if (!first) sb.append(",");
        first = false;
        sb.append(toJson(e.getKey().toString()));
        sb.append(":");
        sb.append(toJson(e.getValue()));
      }
      sb.append("}");
      return sb.toString();
    }
    if (obj instanceof Iterable) {
      StringBuilder sb = new StringBuilder();
      sb.append("[");
      boolean first = true;
      for (Object x : (Iterable<?>) obj) {
        if (!first) sb.append(",");
        first = false;
        sb.append(toJson(x));
      }
      sb.append("]");
      return sb.toString();
    }
    return toJson(obj.toString());
  }
}
