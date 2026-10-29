import com.github.javaparser.*;
import com.github.javaparser.ast.*;
import com.github.javaparser.ast.body.*;
import com.github.javaparser.ast.expr.*;
import com.github.javaparser.ast.stmt.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.*;
import javax.xml.stream.*;

/** Read-only syntax bridge. It never compiles candidates or executes project code. */
public class FeedbackAst {
    static XMLStreamWriter out;
    static void attr(String key, Object value) throws Exception { out.writeAttribute(key, String.valueOf(value)); }
    static void text(String key, String value) throws Exception {
        out.writeStartElement(key); out.writeCharacters(value); out.writeEndElement();
    }
    static String owner(Node n) {
        ArrayList<String> names = new ArrayList<>();
        for (Node p=n.getParentNode().orElse(null); p!=null; p=p.getParentNode().orElse(null)) {
            if (p instanceof TypeDeclaration) names.add(0, ((TypeDeclaration<?>)p).getNameAsString());
        }
        return String.join(".", names);
    }
    static String receiverType(Node n, String scope) {
        Optional<CallableDeclaration> method=n.findAncestor(CallableDeclaration.class);
        if (method.isPresent()) {
            CallableDeclaration<?> declaration=(CallableDeclaration<?>)method.get();
            for (Parameter p: declaration.getParameters()) if (p.getNameAsString().equals(scope)) return p.getTypeAsString();
            List<VariableDeclarator> variables=declaration.findAll(VariableDeclarator.class);
            for (VariableDeclarator v: variables) if (v.getNameAsString().equals(scope)) return v.getTypeAsString();
        }
        return "";
    }
    static void emit(Node node, int shift) throws Exception {
        if (node instanceof CompilationUnit) {
            CompilationUnit cu=(CompilationUnit)node;
            text("package", cu.getPackageDeclaration().map(x -> x.getNameAsString()).orElse(""));
            for (ImportDeclaration i: cu.getImports()) text("import", i.toString().trim());
        }
        for (CallableDeclaration<?> m: node.findAll(CallableDeclaration.class)) {
            out.writeStartElement("method"); attr("name",m.getNameAsString());attr("owner",owner(m));
            attr("start",m.getBegin().get().line-shift);attr("end",m.getEnd().get().line-shift);
            attr("column",m.getBegin().get().column-1);attr("end_column",m.getEnd().get().column);attr("constructor",m instanceof ConstructorDeclaration);
            text("signature",m.getDeclarationAsString(true,true,true));
            for (Parameter p: m.getParameters()) {
                out.writeStartElement("parameter");attr("name",p.getNameAsString());attr("type",p.getTypeAsString());attr("varargs",p.isVarArgs());out.writeEndElement();
            }
            for (AnnotationExpr a: m.getAnnotations()) text("annotation",a.toString());
            out.writeEndElement();
        }
        for (MethodCallExpr c: node.findAll(MethodCallExpr.class)) {
            String scope=c.getScope().map(Object::toString).orElse("");
            out.writeStartElement("call");attr("name",c.getNameAsString());attr("receiver",scope);
            attr("receiver_type",receiverType(c,scope));attr("line",c.getBegin().get().line-shift);
            attr("constructor",false);text("expression",c.toString());
            for (Expression a: c.getArguments()) text("arg",a.toString());out.writeEndElement();
        }
        for (ObjectCreationExpr c: node.findAll(ObjectCreationExpr.class)) {
            out.writeStartElement("call");attr("name",c.getType().getNameAsString());attr("receiver",c.getTypeAsString());
            attr("receiver_type",c.getTypeAsString());attr("line",c.getBegin().get().line-shift);attr("constructor",true);
            text("expression",c.toString());for (Expression a: c.getArguments()) text("arg",a.toString());out.writeEndElement();
        }
        for (ThrowStmt t: node.findAll(ThrowStmt.class)) text("throws",t.getExpression().toString());
        for (ReturnStmt t: node.findAll(ReturnStmt.class)) text("return",t.getExpression().map(x -> x.getClass().getSimpleName()).orElse("void"));
    }
    public static void main(String[] args) throws Exception {
        JavaParser parser=new JavaParser(new ParserConfiguration().setLanguageLevel(ParserConfiguration.LanguageLevel.BLEEDING_EDGE));
        out=XMLOutputFactory.newFactory().createXMLStreamWriter(System.out,"UTF-8");
        out.writeStartDocument("UTF-8","1.0");out.writeStartElement("units");
        for (int i=1;i<args.length;i++) {
            String source=Files.readString(Path.of(args[i]),StandardCharsets.UTF_8);
            out.writeStartElement("unit");attr("index",i-1);
            ParseResult<? extends Node> parsed;
            int shift=0;
            if (args[0].equals("file")) parsed=parser.parse(source);
            else {
                parsed=parser.parseBodyDeclaration(source);
                if (!parsed.isSuccessful()) { parsed=parser.parse("class __Feedback {\n"+source+"\n}");shift=1; }
                if (!parsed.isSuccessful()) { parsed=parser.parse(source);shift=0; }
            }
            if (parsed.isSuccessful() && parsed.getResult().isPresent()) emit(parsed.getResult().get(),shift);
            else text("parse_error",parsed.getProblems().toString());
            out.writeEndElement();
        }
        out.writeEndElement();out.writeEndDocument();out.flush();
    }
}
